"""Download, verify, install and remove the models in the catalog.

Models live under ``~/.cache/cis/models`` by default (override with
``CIS_MODEL_DIR``).  Every file is downloaded from a pinned Hugging
Face revision, checked against its SHA-256 hash, and only then moved into
place.  Interrupted downloads keep a ``.part`` file and resume on the next run.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .core import VERSION
from .model_catalog import ModelFile, ModelSpec, human_size, resolve_url

USER_AGENT = f"cis/{VERSION}"
CHUNK_SIZE = 1024 * 1024


class ModelStoreError(RuntimeError):
    """Base class for model-store failures."""


class ModelDownloadError(ModelStoreError):
    """A model could not be downloaded."""


class ModelIntegrityError(ModelStoreError):
    """A downloaded file did not match its expected hash."""


class DownloadCancelled(ModelStoreError):
    """The caller cancelled a download; the partial file is kept for resume."""


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    model: ModelSpec
    file: ModelFile
    file_index: int
    file_count: int
    file_downloaded: int
    file_total: int
    overall_downloaded: int
    overall_total: int

    @property
    def file_fraction(self) -> float:
        if self.file_total <= 0:
            return 1.0
        return min(1.0, self.file_downloaded / self.file_total)

    @property
    def fraction(self) -> float:
        if self.overall_total <= 0:
            return 1.0
        return min(1.0, self.overall_downloaded / self.overall_total)


ProgressCallback = Callable[[DownloadProgress], None]
VerifyCallback = Callable[[ModelFile, int, int], None]


def default_model_root() -> Path:
    """Return the model cache directory, honouring XDG and the env override."""

    override = os.environ.get("CIS_MODEL_DIR")
    if override is None:
        override = os.environ.get("FANART_SORT_MODEL_DIR")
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
    return base / "cis" / "models"


class ModelStore:
    """Filesystem-backed model store.

    *urlopen* is injectable so tests can run without network access.  It must
    accept a :class:`urllib.request.Request` and return a context-manager
    response with ``read``, ``status`` and ``headers``.
    """

    def __init__(
        self,
        root: Path | None = None,
        *,
        urlopen: Callable[[urllib.request.Request], object] | None = None,
        chunk_size: int = CHUNK_SIZE,
    ) -> None:
        self.root = (
            Path(root).expanduser() if root is not None else default_model_root()
        )
        self._urlopen = urlopen or self._default_urlopen
        self.chunk_size = max(64 * 1024, chunk_size)

    @staticmethod
    def _default_urlopen(request: urllib.request.Request) -> object:
        return urllib.request.urlopen(request, timeout=60)

    # -- Paths ------------------------------------------------------------

    def model_dir(self, spec: ModelSpec) -> Path:
        if not spec.id or spec.id in (".", "..") or "/" in spec.id:
            raise ModelStoreError(f"Unsafe model id: {spec.id!r}")
        return self.root / spec.id

    def file_path(self, spec: ModelSpec, file: ModelFile) -> Path:
        parts = Path(file.path).parts
        if Path(file.path).is_absolute() or ".." in parts:
            raise ModelStoreError(f"Unsafe model file path: {file.path!r}")
        return self.model_dir(spec) / file.path

    def part_path(self, spec: ModelSpec, file: ModelFile) -> Path:
        return self.file_path(spec, file).with_name(
            self.file_path(spec, file).name + ".part"
        )

    # -- Status -----------------------------------------------------------

    def is_installed(self, spec: ModelSpec) -> bool:
        """True when every file exists with the expected size.

        This is a fast check, not a hash verification.  Use :meth:`verify`
        when corruption is suspected.
        """

        for file in spec.files:
            path = self.file_path(spec, file)
            try:
                if not path.is_file() or path.stat().st_size != file.size:
                    return False
            except OSError:
                return False
        return True

    def missing_bytes(self, spec: ModelSpec) -> int:
        """Bytes still needed to install *spec*, including resumed parts."""

        total = 0
        for file in spec.files:
            path = self.file_path(spec, file)
            part = self.part_path(spec, file)
            present = 0
            try:
                if path.is_file() and path.stat().st_size == file.size:
                    present = file.size
                elif part.is_file():
                    part_size = part.stat().st_size
                    if 0 <= part_size <= file.size:
                        present = part_size
            except OSError:
                present = 0
            total += max(0, file.size - present)
        return total

    def disk_usage(self, spec: ModelSpec) -> int:
        total = 0
        for file in spec.files:
            try:
                total += self.file_path(spec, file).stat().st_size
            except OSError:
                pass
        return total

    def installed_models(self) -> list[ModelSpec]:
        from .model_catalog import MODEL_CATALOG

        return [spec for spec in MODEL_CATALOG if self.is_installed(spec)]

    # -- Verification -----------------------------------------------------

    def verify(
        self, spec: ModelSpec, progress: VerifyCallback | None = None
    ) -> list[str]:
        """Hash every file and return human-readable problems."""

        problems: list[str] = []
        for file in spec.files:
            path = self.file_path(spec, file)
            try:
                actual_size = path.stat().st_size
            except OSError:
                problems.append(f"{file.path}: missing")
                continue
            if actual_size != file.size:
                problems.append(
                    f"{file.path}: size {actual_size} != {file.size}"
                )
                continue

            digest = hashlib.sha256()
            done = 0
            try:
                with path.open("rb") as handle:
                    while True:
                        block = handle.read(self.chunk_size)
                        if not block:
                            break
                        digest.update(block)
                        done += len(block)
                        if progress is not None:
                            progress(file, done, file.size)
            except OSError as exc:
                problems.append(f"{file.path}: {exc}")
                continue

            if digest.hexdigest() != file.sha256:
                problems.append(f"{file.path}: SHA-256 mismatch")

        return problems

    # -- Download ---------------------------------------------------------

    def ensure(
        self,
        spec: ModelSpec,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> Path:
        """Install *spec* if needed and return its directory."""

        if self.is_installed(spec):
            return self.model_dir(spec)
        self.download(spec, progress=progress, cancel=cancel)
        if not self.is_installed(spec):
            raise ModelDownloadError(
                f"{spec.id}: download finished but files are incomplete"
            )
        return self.model_dir(spec)

    def download(
        self,
        spec: ModelSpec,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> Path:
        """Download every missing file for *spec*.

        Existing files with the right size are skipped.  Partial downloads are
        resumed when the server honours a Range request.  A cancellation keeps
        the ``.part`` file so the next attempt can continue.
        """

        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.model_dir(spec).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ModelDownloadError(
                f"{spec.id}: cannot create model directory in {self.root}: {exc}"
            ) from exc

        overall_total = spec.size_bytes
        overall_done = 0
        file_count = len(spec.files)

        for index, file in enumerate(spec.files):
            final = self.file_path(spec, file)
            part = self.part_path(spec, file)

            if self._file_is_complete(final, file):
                overall_done += file.size
                self._report(
                    progress,
                    spec,
                    file,
                    index,
                    file_count,
                    file.size,
                    file.size,
                    overall_done,
                    overall_total,
                )
                continue

            if final.exists():
                final.unlink()

            self._download_file(
                spec=spec,
                file=file,
                final=final,
                part=part,
                file_index=index,
                file_count=file_count,
                overall_done=overall_done,
                overall_total=overall_total,
                progress=progress,
                cancel=cancel,
            )
            overall_done += file.size

        return self.model_dir(spec)

    @staticmethod
    def _file_is_complete(path: Path, file: ModelFile) -> bool:
        try:
            return path.is_file() and path.stat().st_size == file.size
        except OSError:
            return False

    def _download_file(
        self,
        *,
        spec: ModelSpec,
        file: ModelFile,
        final: Path,
        part: Path,
        file_index: int,
        file_count: int,
        overall_done: int,
        overall_total: int,
        progress: ProgressCallback | None,
        cancel: threading.Event | None,
    ) -> None:
        part.parent.mkdir(parents=True, exist_ok=True)

        existing = part.stat().st_size if part.is_file() else 0
        if existing > file.size:
            part.unlink()
            existing = 0
        if existing == file.size:
            if self._hash_file(part) == file.sha256:
                os.replace(part, final)
                return
            part.unlink()
            existing = 0

        digest = hashlib.sha256()
        if existing:
            with part.open("rb") as handle:
                while True:
                    block = handle.read(self.chunk_size)
                    if not block:
                        break
                    digest.update(block)

        url = resolve_url(spec, file)
        headers = {"User-Agent": USER_AGENT}
        if existing:
            headers["Range"] = f"bytes={existing}-"

        request = urllib.request.Request(url, headers=headers)
        try:
            response = self._urlopen(request)
        except urllib.error.HTTPError as exc:
            raise ModelDownloadError(
                f"{spec.id}: HTTP {exc.code} for {url}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ModelDownloadError(
                f"{spec.id}: cannot reach {url}: {exc.reason}"
            ) from exc
        except OSError as exc:
            raise ModelDownloadError(f"{spec.id}: {exc}") from exc

        status = self._response_status(response)
        if existing and status != 206:
            # The server ignored the Range request; start over.
            existing = 0
            digest = hashlib.sha256()
            mode = "wb"
        elif existing:
            mode = "ab"
        else:
            mode = "wb"

        downloaded = existing
        self._report(
            progress,
            spec,
            file,
            file_index,
            file_count,
            downloaded,
            file.size,
            overall_done + downloaded,
            overall_total,
        )

        try:
            with response, part.open(mode) as handle:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise DownloadCancelled(
                            f"{spec.id}: download cancelled; partial file kept"
                        )
                    block = response.read(self.chunk_size)
                    if not block:
                        break
                    handle.write(block)
                    digest.update(block)
                    downloaded += len(block)
                    self._report(
                        progress,
                        spec,
                        file,
                        file_index,
                        file_count,
                        downloaded,
                        file.size,
                        overall_done + downloaded,
                        overall_total,
                    )
        except DownloadCancelled:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise ModelDownloadError(
                f"{spec.id}: interrupted while downloading {file.path}: {exc}"
            ) from exc

        if downloaded != file.size:
            raise ModelDownloadError(
                f"{spec.id}: {file.path} is {downloaded} bytes, "
                f"expected {file.size}; partial file kept for resume"
            )

        actual_hash = digest.hexdigest()
        if actual_hash != file.sha256:
            part.unlink(missing_ok=True)
            raise ModelIntegrityError(
                f"{spec.id}: {file.path} failed SHA-256 verification "
                f"({actual_hash})"
            )

        os.replace(part, final)

    @staticmethod
    def _hash_file(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                block = handle.read(chunk_size)
                if not block:
                    break
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _response_status(response: object) -> int:
        status = getattr(response, "status", None)
        if status is not None:
            return int(status)
        getcode = getattr(response, "getcode", None)
        if callable(getcode):
            code = getcode()
            if code is not None:
                return int(code)
        return 200

    @staticmethod
    def _report(
        progress: ProgressCallback | None,
        spec: ModelSpec,
        file: ModelFile,
        file_index: int,
        file_count: int,
        file_downloaded: int,
        file_total: int,
        overall_downloaded: int,
        overall_total: int,
    ) -> None:
        if progress is None:
            return
        progress(
            DownloadProgress(
                model=spec,
                file=file,
                file_index=file_index,
                file_count=file_count,
                file_downloaded=file_downloaded,
                file_total=file_total,
                overall_downloaded=overall_downloaded,
                overall_total=overall_total,
            )
        )

    # -- Removal ----------------------------------------------------------

    def remove(self, spec: ModelSpec) -> bool:
        """Delete an installed model.  Returns True if anything was removed."""

        directory = self.model_dir(spec)
        if not directory.exists():
            return False
        try:
            shutil.rmtree(directory)
        except OSError as exc:
            raise ModelStoreError(
                f"{spec.id}: cannot remove {directory}: {exc}"
            ) from exc
        return True


def free_space(path: Path) -> int:
    """Free bytes on the filesystem containing *path* (creating ancestors)."""

    probe = path
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return 0


def format_progress(progress: DownloadProgress) -> str:
    """One-line progress summary suitable for a terminal."""

    files = f"{progress.file_index + 1}/{progress.file_count}"
    return (
        f"{progress.model.id} {files} {progress.file.path} "
        f"{human_size(progress.file_downloaded)}/"
        f"{human_size(progress.file_total)} "
        f"({progress.fraction:.0%})"
    )
