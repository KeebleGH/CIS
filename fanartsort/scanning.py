"""GTK-free background scanner for CLIP folder recommendations.

The scanner works in two phases:

1. **Query window** - embed the current image first, then the next two images
   in the source folder.  This makes the current comparison available quickly
   and warms the cache for the next couple of images the user will see.
2. **Corpus scan** - walk the destination folders recursively and rank every
   folder that directly contains images ("leaf" folders) on those images
   alone.  Images are embedded in batches of at most ``buffer_size`` (3 by
   default), ordered round-robin across folders so the first batches cover
   several folders.  The scan publishes snapshots as it progresses, so callers
   can show partial results instead of waiting for the whole corpus.

Candidates always come from the requested destination folders.  Folders
elsewhere on disk - even when their images are already in the embedding cache
- are never suggested.

Only one worker thread runs per scan.  A new scan cancels the previous one;
embeddings written by the old scan remain in the cache and are reused.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .core import find_images, find_images_recursive, is_within, resolve_path
from .embedding_cache import EmbeddingCache
from .similarity import ScanCoverage, ScanSnapshot, rank_folders

UpdateCallback = Callable[[ScanSnapshot], None]


def collect_folder_images(
    folders: Sequence[Path],
    *,
    recursive: bool = True,
    cancel: threading.Event | None = None,
    blocked_folders: Sequence[Path] = (),
    included_folders: Sequence[Path] = (),
) -> tuple[dict[Path, list[Path]], list[str]]:
    """Collect images for each destination folder, recording unreadable ones.

    When *recursive* is true, an unreadable nested directory is recorded in
    the returned error list but does not discard readable siblings.  Blocked
    destination subtrees are pruned before they are walked unless an included
    folder re-enables them.  A partially blocked destination root is still
    walked so its included descendants are found; files directly in that root
    are returned here and filtered by the later leaf-folder stage.  Setting
    *cancel* aborts the collection with ``InterruptedError``.
    """

    blocked = [
        resolve_path(Path(folder)) for folder in blocked_folders
    ]
    included = [
        resolve_path(Path(folder)) for folder in included_folders
    ]

    def skip_dir(folder: Path) -> bool:
        """True when *folder* is blocked and contains no inclusion override."""

        if not blocked:
            return False
        folder = resolve_path(folder)
        if not any(is_within(folder, root) for root in blocked):
            return False
        if any(is_within(folder, root) for root in included):
            return False
        return not any(is_within(root, folder) for root in included)

    images: dict[Path, list[Path]] = {}
    errors: list[str] = []
    for folder in folders:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("image discovery cancelled")
        folder = Path(folder)
        if skip_dir(folder):
            images[folder] = []
            continue
        folder_errors: list[str] = []
        try:
            found = (
                find_images_recursive(
                    folder,
                    errors=folder_errors,
                    cancel=cancel,
                    skip_dir=skip_dir,
                )
                if recursive
                else find_images(folder)
            )
        except InterruptedError:
            raise
        except OSError as exc:
            images[folder] = []
            errors.append(f"{folder}: {exc}")
        else:
            images[folder] = found
            errors.extend(folder_errors)
    return images, errors


def interleaved_paths(
    images_by_folder: Mapping[Path, Sequence[Path]]
) -> list[Path]:
    """Return paths round-robin across folders, natural order within each."""

    queues = [list(paths) for paths in images_by_folder.values()]
    order: list[Path] = []
    index = 0
    while True:
        added = False
        for queue in queues:
            if index < len(queue):
                order.append(queue[index])
                added = True
        if not added:
            break
        index += 1
    return order


def group_leaf_images(
    images_by_folder: Mapping[Path, Sequence[Path]],
    *,
    cancel: threading.Event | None = None,
) -> dict[Path, list[Path]]:
    """Regroup recursively collected images by their immediate parent.

    Paths and folders are resolved so the same image reached from two
    destination roots is only counted once.  Ordering follows the original
    walk; an image is kept in the first folder it was discovered in.
    """

    grouped: dict[Path, list[Path]] = {}
    seen: set[Path] = set()
    for images in images_by_folder.values():
        for path in images:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("leaf grouping cancelled")
            resolved = resolve_path(path)
            if resolved in seen:
                continue
            seen.add(resolved)
            grouped.setdefault(resolved.parent, []).append(resolved)
    return grouped


class _ScanJob:
    """State and worker thread for one scan request."""

    def __init__(
        self,
        engine: "ScanEngine",
        query: Path,
        upcoming: Sequence[Path],
        folders: Sequence[Path],
        recursive: bool,
        *,
        blocked_folders: Sequence[Path] = (),
        included_folders: Sequence[Path] = (),
    ) -> None:
        self.engine = engine
        self.query = Path(query)
        self.upcoming = [Path(path) for path in upcoming]
        self.folders = [Path(folder) for folder in folders]
        self.recursive = recursive
        self.source_folder = resolve_path(self.query.parent)
        self.blocked_folders = [
            resolve_path(Path(folder)) for folder in blocked_folders
        ]
        self.included_folders = [
            resolve_path(Path(folder)) for folder in included_folders
        ]

        self.cancel_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="fanart-sort-scan", daemon=True
        )
        self._lock = threading.Lock()

        self.folder_images: dict[Path, list[Path]] = {}
        self.vectors: dict[Path, np.ndarray] = {}
        self.errors: list[str] = []
        self.query_vector: np.ndarray | None = None
        self.query_error: str | None = None
        self.total = 0
        self.complete = False
        self.snapshot: ScanSnapshot | None = None

    def _is_excluded(self, folder: Path) -> bool:
        """True when *folder* must never be suggested for this query."""

        folder = resolve_path(folder)
        # Hidden folders are never shown by the app.
        if folder.name.startswith("."):
            return True
        # The whole source subtree, including the folder being sorted.
        if is_within(folder, self.source_folder):
            return True
        # Parent folders of the source folder.
        if folder in self.source_folder.parents:
            return True
        # User exclusions, unless an inclusion override re-enables the path.
        if any(
            is_within(folder, root) for root in self.blocked_folders
        ) and not any(
            is_within(folder, root) for root in self.included_folders
        ):
            return True
        return False

    # -- Control ----------------------------------------------------------

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.cancel_event.set()

    def wait(self, timeout: float | None = None) -> ScanSnapshot | None:
        # A registration/close race can observe a job whose worker thread has
        # not been started yet; joining it would raise RuntimeError.
        if self.thread.ident is None:
            return self.snapshot
        self.thread.join(timeout)
        return self.snapshot

    def _cancelled(self) -> bool:
        return self.cancel_event.is_set()

    # -- Embedding helpers ------------------------------------------------

    def _cache_load(self, path: Path) -> np.ndarray | None:
        return self.engine.cache.load(
            self.engine.model_id,
            path,
            expected_dim=self.engine.embed_dim,
        )

    @staticmethod
    def _clean_vector(
        vector: np.ndarray, expected_dim: int | None = None
    ) -> np.ndarray | None:
        try:
            array = np.asarray(vector, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            return None
        if array.size == 0 or not np.all(np.isfinite(array)):
            return None
        if expected_dim is not None and array.size != expected_dim:
            return None
        norm = float(np.linalg.norm(array))
        if not np.isfinite(norm) or norm <= 0.0:
            return None
        return array / norm

    def _embed_single(
        self, path: Path, *, cache: bool = True
    ) -> np.ndarray | None:
        cached = self._cache_load(path)
        if cached is not None:
            return cached
        try:
            vector = self.engine.embedder.embed(str(path))
        except Exception as exc:  # noqa: BLE001 - corrupt image, reported
            self.errors.append(f"{path}: {exc}")
            return None
        array = self._clean_vector(vector, self.engine.embed_dim)
        if array is None:
            self.errors.append(f"{path}: embedder returned an invalid vector")
            return None
        if cache:
            try:
                self.engine.cache.store(self.engine.model_id, path, array)
            except (OSError, ValueError) as exc:
                self.errors.append(f"{path}: cannot cache embedding: {exc}")
        return array

    def _embed_paths(self, paths: Sequence[Path]) -> dict[Path, np.ndarray]:
        results: dict[Path, np.ndarray] = {}
        pending: list[Path] = []
        for path in paths:
            cached = self._cache_load(path)
            if cached is not None:
                results[path] = cached
            else:
                pending.append(path)
        if not pending:
            return results

        try:
            output = self.engine.embedder.embed_many(
                [str(path) for path in pending]
            )
            array = np.asarray(output, dtype=np.float32)
            if array.ndim == 1:
                array = array[None, :]
            if array.ndim != 2 or array.shape[0] != len(pending):
                raise ValueError(
                    f"embedder returned shape {array.shape} for "
                    f"{len(pending)} images"
                )
        except Exception:
            # A single corrupt image must not abort the whole batch.
            for path in pending:
                if self._cancelled():
                    break
                vector = self._embed_single(path, cache=False)
                if vector is not None:
                    results[path] = vector
        else:
            for path, vector in zip(pending, array):
                clean = self._clean_vector(vector, self.engine.embed_dim)
                if clean is None:
                    self.errors.append(
                        f"{path}: embedder returned an invalid vector"
                    )
                    continue
                results[path] = clean

        for path, vector in results.items():
            if path not in pending:
                continue
            if self._cancelled():
                break
            try:
                self.engine.cache.store(self.engine.model_id, path, vector)
            except (OSError, ValueError) as exc:
                self.errors.append(f"{path}: cannot cache embedding: {exc}")
        return results

    # -- Snapshot ---------------------------------------------------------

    def _emit(self) -> None:
        with self._lock:
            matches = (
                rank_folders(
                    self.query_vector,
                    self.folder_images,
                    self.vectors,
                    top_folders=self.engine.top_folders,
                    top_images=self.engine.top_images,
                )
                if self.query_vector is not None
                else ()
            )
            snapshot = ScanSnapshot(
                query=self.query,
                matches=matches,
                coverage=ScanCoverage(
                    embedded=len(self.vectors),
                    total=self.total,
                    complete=self.complete,
                    errors=tuple(self.errors),
                ),
                query_error=self.query_error,
            )
            self.snapshot = snapshot
        self.engine._publish(self, snapshot)

    # -- Corpus strategy --------------------------------------------------

    @staticmethod
    def _resolved_folder(folder: Path) -> Path | None:
        """Resolve *folder*, returning ``None`` when it is unusable."""

        try:
            return Path(folder).resolve()
        except (OSError, RuntimeError, TypeError, ValueError):
            return None

    @classmethod
    def _is_in_requested_tree(
        cls, folder: Path, requested_roots: Sequence[Path]
    ) -> bool:
        """True when *folder* is a requested root or one of its descendants.

        ``group_leaf_images`` resolves image paths, so a symlinked image can
        otherwise surface its real parent outside the destination tree.  Such
        leaves are not valid candidates and are dropped along with their
        images.
        """

        resolved = cls._resolved_folder(folder)
        if resolved is None:
            return False
        return any(
            is_within(resolved, root) for root in requested_roots
        )

    def _scan_leaf_folders(self) -> None:
        """Rank every destination leaf folder on the images it contains."""

        collected, folder_errors = collect_folder_images(
            self.folders,
            recursive=self.recursive,
            cancel=self.cancel_event,
            blocked_folders=self.blocked_folders,
            included_folders=self.included_folders,
        )
        self.errors.extend(folder_errors)

        requested_roots: list[Path] = []
        for folder in self.folders:
            resolved = self._resolved_folder(folder)
            if resolved is not None:
                requested_roots.append(resolved)

        grouped = group_leaf_images(collected, cancel=self.cancel_event)
        self.folder_images = {
            folder: images
            for folder, images in grouped.items()
            if folder.is_dir()
            and not self._is_excluded(folder)
            and self._is_in_requested_tree(folder, requested_roots)
        }
        order = interleaved_paths(self.folder_images)
        self.total = len(order)

        # Reuse every embedding that is already on disk.
        for path in order:
            if self._cancelled():
                return
            cached = self._cache_load(path)
            if cached is not None:
                self.vectors[path] = cached

        self._embed_remaining(order)

    def _embed_remaining(self, order: Sequence[Path]) -> None:
        """Publish the merged snapshot, then embed only the missing vectors."""

        self._emit()
        if self._cancelled():
            return

        pending = [path for path in order if path not in self.vectors]
        step = self.engine.buffer_size
        # Ranking the whole corpus on every tiny batch is wasteful for large
        # collections.  Publish roughly 20 updates per scan.
        emit_every = max(1, len(pending) // (step * 20))
        for batch_index, offset in enumerate(range(0, len(pending), step)):
            if self._cancelled():
                return
            batch = pending[offset : offset + step]
            self.vectors.update(self._embed_paths(batch))
            if (
                batch_index % emit_every == 0
                or offset + step >= len(pending)
            ):
                self._emit()

    # -- Worker -----------------------------------------------------------

    def _run(self) -> None:
        try:
            if self._cancelled():
                return
            # The current image is the most urgent: embed it before walking
            # the destination folders, so a slow corpus never delays it.
            self.query_vector = self._embed_single(self.query)
            if self.query_vector is None:
                self.query_error = (
                    self.errors[-1]
                    if self.errors
                    else f"{self.query}: could not embed query image"
                )
                return
            self._emit()
            if self._cancelled():
                return

            # Warm the next two source images before starting the corpus.
            window = [
                path
                for path in self.upcoming
                if path != self.query
            ][: max(0, self.engine.buffer_size - 1)]
            if window:
                self._embed_paths(window)
                if self._cancelled():
                    return

            self._scan_leaf_folders()

            if not self._cancelled():
                self.complete = True
        except InterruptedError:
            return
        except Exception as exc:  # noqa: BLE001 - surfaced in the snapshot
            self.errors.append(str(exc))
        finally:
            try:
                if not self._cancelled():
                    self.complete = True
                self._emit()
            finally:
                if not self._cancelled() and self.engine.prune_cache:
                    try:
                        self.engine.cache.prune(self.engine.model_id)
                    except Exception:  # noqa: BLE001 - cleanup is best effort
                        pass
                self.engine._job_finished(self)


class ScanEngine:
    """Facade that owns the current background scan."""

    def __init__(
        self,
        embedder: object,
        cache: EmbeddingCache | None = None,
        *,
        buffer_size: int = 3,
        top_folders: int = 3,
        top_images: int = 10,
        on_update: UpdateCallback | None = None,
        prune_cache: bool = True,
    ) -> None:
        if buffer_size < 1:
            raise ValueError("buffer_size must be at least 1")
        if top_folders < 1:
            raise ValueError("top_folders must be at least 1")
        if top_images < 1:
            raise ValueError("top_images must be at least 1")
        self.embedder = embedder
        self.cache = cache if cache is not None else EmbeddingCache()
        self.buffer_size = int(buffer_size)
        self.top_folders = int(top_folders)
        self.top_images = int(top_images)
        self.on_update = on_update
        self.prune_cache = bool(prune_cache)

        spec = getattr(embedder, "spec", None)
        self.model_id = str(getattr(spec, "id", "unknown"))
        self.embed_dim = getattr(spec, "embed_dim", None)

        self._lock = threading.Lock()
        self._current: _ScanJob | None = None
        self._jobs: set[_ScanJob] = set()
        self._closed = False

    def start(
        self,
        query: Path,
        *,
        upcoming: Sequence[Path] = (),
        folders: Sequence[Path],
        recursive: bool = True,
        blocked_folders: Sequence[Path] = (),
        included_folders: Sequence[Path] = (),
    ) -> None:
        """Start a new scan, cancelling any scan still in progress."""

        job = _ScanJob(
            self,
            query,
            upcoming,
            folders,
            recursive,
            blocked_folders=blocked_folders,
            included_folders=included_folders,
        )
        with self._lock:
            previous = self._current
            self._current = job
            self._jobs.add(job)
            self._closed = False
            # Start while holding the lock.  close()/wait()/cancel(wait=True)
            # can then never capture a registered job whose thread has not
            # been started yet (joining such a thread raises RuntimeError).
            try:
                job.start()
            except BaseException:
                self._jobs.discard(job)
                if self._current is job:
                    self._current = previous
                raise
            # Cancel the old scan only once the replacement is running.  A
            # failed thread start therefore leaves the previous scan usable.
            if previous is not None:
                previous.cancel()

    def cancel(self, *, wait: bool = False) -> None:
        with self._lock:
            job = self._current
            jobs = list(self._jobs)
        if job is not None:
            job.cancel()
        if wait:
            for pending in jobs:
                if pending.thread is threading.current_thread():
                    continue
                pending.wait()

    def wait(self, timeout: float | None = None) -> ScanSnapshot | None:
        with self._lock:
            job = self._current
        if job is None:
            return None
        if job.thread is threading.current_thread():
            return job.snapshot
        return job.wait(timeout)

    @property
    def snapshot(self) -> ScanSnapshot | None:
        with self._lock:
            job = self._current
        return job.snapshot if job is not None else None

    @property
    def is_running(self) -> bool:
        with self._lock:
            job = self._current
        return job is not None and job.thread.is_alive()

    def _publish(self, job: _ScanJob, snapshot: ScanSnapshot) -> None:
        # Intentionally no lock while invoking user code: a callback may call
        # close() or cancel(wait=True), which would deadlock if publishing
        # held a lock that those methods need.  A callback may therefore race
        # with a very recent scan swap; consumers should compare the snapshot
        # query if they need to ignore stale updates.
        with self._lock:
            if self._closed or self._current is not job:
                return
        callback = self.on_update
        if callback is not None:
            callback(snapshot)

    def _job_finished(self, job: _ScanJob) -> None:
        with self._lock:
            self._jobs.discard(job)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            jobs = list(self._jobs)
            current = self._current
        if current is not None:
            current.cancel()
        for job in jobs:
            job.cancel()
        for job in jobs:
            if job.thread is threading.current_thread():
                continue
            job.wait()
