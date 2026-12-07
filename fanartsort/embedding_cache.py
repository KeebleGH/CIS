"""Disk cache for CLIP image embeddings.

An entry is keyed by the model id and the image's resolved path.  A small JSON
sidecar records the file size and modification time; when either changes the
entry is treated as a miss and overwritten in place.  This keeps one cache
file per image path instead of accumulating an orphan for every edit.

``prune()`` removes entries whose source file has disappeared or changed, and
entries left over from older cache layouts.

Writes are atomic, so a crash or a second process cannot leave a partially
written vector behind.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from .core import is_image, natural_key

try:  # numpy is optional so cache paths/stats work without the ML runtime
    import numpy as np
except ImportError:  # pragma: no cover - depends on the environment
    np = None  # type: ignore[assignment]


def _require_numpy():
    if np is None:
        raise RuntimeError("numpy is required for CLIP embedding caches")
    return np


def default_cache_root() -> Path:
    """Return the embedding cache directory, honouring XDG and env overrides.

    Per the XDG base-directory spec a relative ``XDG_CACHE_HOME`` is ignored.
    """

    override = os.environ.get("FANART_SORT_EMBEDDING_DIR")
    if override:
        return Path(override).expanduser()
    cache_home = os.environ.get("XDG_CACHE_HOME")
    base: Path | None = None
    if cache_home:
        candidate = Path(cache_home).expanduser()
        if candidate.is_absolute():
            base = candidate
    if base is None:
        base = Path.home() / ".cache"
    return base / "fanart-sort" / "embeddings"


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Size and entry count for one model's embedding cache."""

    entries: int = 0
    bytes: int = 0


class EmbeddingCache:
    """Filesystem-backed cache of unit-length embedding vectors."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (
            Path(root).expanduser() if root is not None else default_cache_root()
        )
        self._lock = threading.Lock()

    def _validate_model_id(self, model_id: str) -> str:
        if (
            not model_id
            or model_id in (".", "..")
            or "/" in model_id
            or "\\" in model_id
            or "\0" in model_id
        ):
            raise ValueError(f"Unsafe model id: {model_id!r}")
        return model_id

    def _paths(
        self, model_id: str, path: Path
    ) -> tuple[Path, Path, Path]:
        model_id = self._validate_model_id(model_id)
        resolved = Path(path).resolve()
        raw = f"{model_id}\0{resolved}".encode("utf-8", "surrogateescape")
        key = hashlib.sha256(raw).hexdigest()
        directory = self.root / model_id
        return (
            directory / f"{key}.npy",
            directory / f"{key}.json",
            resolved,
        )

    def path_for(self, model_id: str, path: Path) -> Path:
        """Return the cache file path for *path* under *model_id*."""

        vector_path, _sidecar, _resolved = self._paths(model_id, Path(path))
        return vector_path

    def _write_atomic(self, target: Path, writer) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(
            f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            writer(temporary)
            os.replace(temporary, target)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def _read_metadata(sidecar: Path) -> dict | None:
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        return metadata if isinstance(metadata, dict) else None

    @staticmethod
    def _read_vector(
        vector_path: Path, expected_dim: int | None = None
    ) -> np.ndarray | None:
        np = _require_numpy()
        if not vector_path.is_file():
            return None
        try:
            vector = np.load(vector_path, allow_pickle=False)
        except (OSError, ValueError, EOFError):
            return None

        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if expected_dim is not None and vector.size != expected_dim:
            return None
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            return None
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0.0:
            return None
        return vector / norm

    def _load_entry(
        self,
        model_id: str,
        path: Path,
        *,
        require_current: bool,
        expected_dim: int | None = None,
    ) -> np.ndarray | None:
        """Load one cache entry, optionally requiring a current source file."""

        # An unsafe model id is a programming error, not a cache miss.
        self._validate_model_id(model_id)
        try:
            vector_path, sidecar_path, resolved = self._paths(model_id, path)
        except (OSError, RuntimeError, ValueError):
            return None
        if not vector_path.is_file() or not sidecar_path.is_file():
            return None
        metadata = self._read_metadata(sidecar_path)
        if metadata is None or metadata.get("path") != str(resolved):
            return None
        if require_current:
            try:
                stat = resolved.stat()
            except OSError:
                return None
            if metadata.get("size") != stat.st_size:
                return None
            if metadata.get("mtime_ns") != stat.st_mtime_ns:
                return None
        vector = self._read_vector(vector_path, expected_dim)
        if vector is None:
            return None
        stored_dim = metadata.get("dim")
        if stored_dim is not None and stored_dim != vector.size:
            return None
        return vector

    def load(
        self,
        model_id: str,
        path: Path,
        *,
        expected_dim: int | None = None,
    ) -> np.ndarray | None:
        """Return the cached unit vector for *path*, or ``None``."""

        return self._load_entry(
            model_id,
            Path(path),
            require_current=True,
            expected_dim=expected_dim,
        )

    def cached_folders(
        self,
        model_id: str,
        *,
        cancel: threading.Event | None = None,
    ) -> dict[Path, dict[Path, np.ndarray]]:
        """Return current cache entries grouped by their immediate parent.

        The result is ``folder -> {image_path: unit_vector}``.  Entries whose
        source file disappeared, changed, has a corrupt sidecar/vector, is
        not a visible image, or lives in a hidden leaf folder are silently
        skipped.  Setting *cancel* aborts the walk with ``InterruptedError``.
        """

        _require_numpy()
        model_id = self._validate_model_id(model_id)
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cache corpus discovery cancelled")
        directory = self.root / model_id
        if not directory.is_dir():
            return {}

        grouped: dict[Path, dict[Path, np.ndarray]] = {}
        try:
            sidecars = sorted(directory.glob("*.json"))
        except OSError:
            return {}

        for sidecar in sidecars:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("cache corpus discovery cancelled")
            metadata = self._read_metadata(sidecar)
            if metadata is None:
                continue
            recorded = metadata.get("path")
            if not isinstance(recorded, str):
                continue
            path = Path(recorded)
            try:
                vector_path, expected_sidecar, resolved = self._paths(
                    model_id, path
                )
            except (OSError, RuntimeError, ValueError):
                continue
            if expected_sidecar != sidecar:
                # The sidecar is not keyed by the path it claims to describe.
                continue
            if recorded != str(resolved):
                # Only canonical, resolved paths are written by ``store``.
                # Reject aliases and relative paths from a damaged cache.
                continue
            if not is_image(resolved):
                continue
            parent = resolved.parent
            if parent.name.startswith("."):
                # Hidden folders are never shown by the folder browser.
                continue
            if not parent.is_dir():
                continue
            try:
                stat = resolved.stat()
            except OSError:
                continue
            if metadata.get("size") != stat.st_size:
                continue
            if metadata.get("mtime_ns") != stat.st_mtime_ns:
                continue
            vector = self._read_vector(vector_path)
            if vector is None:
                continue
            stored_dim = metadata.get("dim")
            if stored_dim is not None and stored_dim != vector.size:
                continue
            grouped.setdefault(parent, {})[resolved] = vector

        if cancel is not None and cancel.is_set():
            raise InterruptedError("cache corpus discovery cancelled")

        ordered: dict[Path, dict[Path, np.ndarray]] = {}
        for folder in sorted(grouped, key=lambda path: str(path).casefold()):
            entries = grouped[folder]
            ordered[folder] = {
                path: entries[path]
                for path in sorted(
                    entries, key=lambda item: natural_key(item.name)
                )
            }
        return ordered

    def _store_locked(
        self, model_id: str, path: Path, vector: np.ndarray
    ) -> None:
        np = _require_numpy()
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise ValueError("Cannot cache an empty or non-finite embedding")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError("Cannot cache a zero embedding")
        vector = vector / norm

        stat = path.stat()
        vector_path, sidecar_path, resolved = self._paths(model_id, path)
        metadata = {
            "path": str(resolved),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "dim": int(vector.size),
        }

        def write_vector(temporary: Path) -> None:
            with temporary.open("wb") as handle:
                np.save(handle, vector, allow_pickle=False)

        def write_metadata(temporary: Path) -> None:
            temporary.write_text(
                json.dumps(metadata, sort_keys=True), encoding="utf-8"
            )

        self._write_atomic(vector_path, write_vector)
        self._write_atomic(sidecar_path, write_metadata)

    def store(self, model_id: str, path: Path, vector: np.ndarray) -> None:
        """Normalize and atomically write *vector* for *path*."""

        path = Path(path)
        with self._lock:
            self._store_locked(model_id, path, vector)

    def relocate(
        self, model_id: str, old_path: Path, new_path: Path
    ) -> np.ndarray | None:
        """Move one cache entry from *old_path* to *new_path*.

        The old image does not need to exist any more: the UI calls this after
        moving the file.  The destination must exist because its size and
        mtime are recorded in the new sidecar.  Returns the normalized vector,
        or ``None`` when there is no usable old entry.
        """

        old_path = Path(old_path)
        new_path = Path(new_path)
        with self._lock:
            vector = self._load_entry(
                model_id, old_path, require_current=False
            )
            if vector is None:
                return None
            try:
                self._store_locked(model_id, new_path, vector)
            except (OSError, ValueError):
                return None
            try:
                old_vector, old_sidecar, _resolved = self._paths(
                    model_id, old_path
                )
                new_vector, _new_sidecar, _new_resolved = self._paths(
                    model_id, new_path
                )
            except (OSError, RuntimeError, ValueError):
                return vector
            if old_vector != new_vector:
                for target in (old_vector, old_sidecar):
                    try:
                        target.unlink(missing_ok=True)
                    except OSError:
                        pass
            return vector

    def prune(self, model_id: str | None = None) -> int:
        """Remove stale entries and return how many were deleted.

        An entry is stale when its source image is missing, has changed size
        or mtime, has an unreadable sidecar, or has no sidecar at all (an old
        cache layout).  Only the selected model's directory is touched, or the
        whole cache when *model_id* is ``None``.
        """

        with self._lock:
            return self._prune_locked(model_id)

    def _prune_locked(self, model_id: str | None) -> int:
        if model_id is not None:
            directories = [self.root / self._validate_model_id(model_id)]
        else:
            directories = (
                [path for path in self.root.iterdir() if path.is_dir()]
                if self.root.is_dir()
                else []
            )

        removed = 0
        for directory in directories:
            if not directory.is_dir():
                continue
            for sidecar in list(directory.glob("*.json")):
                vector = sidecar.with_suffix(".npy")
                if self._sidecar_is_current(directory.name, sidecar):
                    continue
                removed_vector = self._unlink_entry(vector)
                removed_sidecar = self._unlink_entry(sidecar)
                if removed_vector or removed_sidecar:
                    removed += 1
            for vector in list(directory.glob("*.npy")):
                if vector.with_suffix(".json").is_file():
                    continue
                if self._unlink_entry(vector):
                    removed += 1
            for temporary in set(directory.glob("*.tmp")) | set(
                directory.glob(".*.tmp")
            ):
                if self._unlink_entry(temporary):
                    removed += 1
        return removed

    @staticmethod
    def _unlink_entry(path: Path) -> bool:
        """Remove a cache file, tolerating directories and OS errors."""

        try:
            if path.is_dir() and not path.is_symlink():
                return False
            path.unlink(missing_ok=True)
            return True
        except OSError:
            return False

    def _sidecar_is_current(self, model_id: str, sidecar: Path) -> bool:
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return False
        if not isinstance(metadata, dict):
            return False
        recorded = metadata.get("path")
        if not isinstance(recorded, str):
            return False
        try:
            vector_path, expected_sidecar, resolved = self._paths(
                model_id, Path(recorded)
            )
        except ValueError:
            return False
        except (OSError, RuntimeError):
            # A transient resolution failure must not delete a valid entry.
            return True
        if expected_sidecar != sidecar or str(resolved) != recorded:
            # The sidecar does not belong to this path/model, so it can never
            # be loaded through the cache API.
            return False
        try:
            stat = Path(recorded).stat()
        except (FileNotFoundError, ValueError):
            # A missing file or an unusable recorded path (for example one
            # containing NUL) means the entry is stale.
            return False
        except OSError:
            # The source may be on a temporarily unavailable mount.  Keep the
            # entry instead of deleting a valid embedding on a transient error.
            return True
        return (
            metadata.get("size") == stat.st_size
            and metadata.get("mtime_ns") == stat.st_mtime_ns
            and vector_path.is_file()
        )

    def stats(self, model_id: str | None = None) -> CacheStats:
        """Return the entry count and on-disk size for one or all models.

        Entries are the ``.npy`` vectors; the size covers every file in the
        selected model directory, including the JSON sidecars.
        """

        with self._lock:
            if model_id is not None:
                directories = [self.root / self._validate_model_id(model_id)]
            else:
                directories = (
                    [path for path in self.root.iterdir() if path.is_dir()]
                    if self.root.is_dir()
                    else []
                )

            entries = 0
            total_bytes = 0
            for directory in directories:
                if not directory.is_dir():
                    continue
                for path in directory.iterdir():
                    try:
                        if not path.is_file():
                            continue
                        total_bytes += path.stat().st_size
                    except OSError:
                        continue
                    if path.suffix == ".npy":
                        entries += 1
            return CacheStats(entries=entries, bytes=total_bytes)

    def clear(self, model_id: str | None = None) -> None:
        """Delete cached embeddings for one model, or the whole cache."""

        with self._lock:
            target = (
                self.root / self._validate_model_id(model_id)
                if model_id is not None
                else self.root
            )
            if target.exists():
                shutil.rmtree(target)
