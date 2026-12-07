"""GTK-free controller for the CLIP folder suggestions.

The module deliberately avoids heavy imports at import time.  ``numpy``,
``Pillow``, ``onnxruntime``, ``fanartsort.scanning`` and
``fanartsort.embedding_cache`` are only imported when a model actually has to
be loaded or a scan has to be started.  The GTK app can therefore import this
module and show a setup hint even when the optional ML runtime is missing.

The controller owns the worker threads:

* downloading/installing the CLIP weights (explicit user action),
* creating the ONNX session once and reusing the embedder for every scan,
* starting/cancelling background scans.

Every callback runs on the thread that produced the update.  A GTK caller
must forward updates to the main loop itself, for example with
``GLib.idle_add``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

from . import ml_env
from .core import resolve_path
from .model_catalog import ModelSpec, default_embedder, human_size
from .model_store import DownloadCancelled, DownloadProgress, ModelStore

PHASE_RUNTIME_MISSING = "runtime_missing"
PHASE_MODEL_MISSING = "model_missing"
PHASE_LOADING_MODEL = "loading_model"
PHASE_SCANNING = "scanning"
PHASE_READY = "ready"
PHASE_QUERY_ERROR = "query_error"
PHASE_ERROR = "error"

# How many folder suggestions the UI shows (and ranks) at most.
SUGGESTION_LIMIT = 5

# Results returned by SuggestionController.remove_model().  Busy and
# already-absent are deliberately distinct so the window can report the right
# outcome.
REMOVE_MODEL_REMOVED = "removed"
REMOVE_MODEL_NOT_INSTALLED = "not_installed"
REMOVE_MODEL_BUSY = "busy"

PHASES = (
    PHASE_RUNTIME_MISSING,
    PHASE_MODEL_MISSING,
    PHASE_LOADING_MODEL,
    PHASE_SCANNING,
    PHASE_READY,
    PHASE_QUERY_ERROR,
    PHASE_ERROR,
)


@dataclass(frozen=True, slots=True)
class SuggestionMatch:
    """One folder recommendation shown in the sidebar."""

    folder: Path
    score: float
    best_image: Path | None = None
    best_score: float = 0.0
    image_count: int = 0


@dataclass(frozen=True, slots=True)
class SuggestionUpdate:
    """A complete, immutable snapshot of what the suggestion UI should show."""

    phase: str
    query: Path | None = None
    matches: tuple[SuggestionMatch, ...] = ()
    embedded: int = 0
    total: int = 0
    errors: tuple[str, ...] = ()
    query_error: str | None = None
    message: str | None = None
    complete: bool = False
    downloaded: int = 0
    download_total: int = 0
    download_speed: float | None = None
    # Monotonic emission order.  Updates are marshalled to the GTK main loop
    # from several worker threads; the UI uses this to ignore an older update
    # that was queued after a newer one.
    sequence: int = 0

    @property
    def scan_fraction(self) -> float | None:
        if self.total <= 0:
            return None
        return min(1.0, max(0.0, self.embedded / self.total))

    @property
    def download_fraction(self) -> float | None:
        if self.download_total <= 0:
            return None
        return min(1.0, max(0.0, self.downloaded / self.download_total))

    @property
    def download_percent(self) -> float | None:
        fraction = self.download_fraction
        if fraction is None:
            return None
        percent = int(fraction * 100.0)
        if self.downloaded < self.download_total:
            # Never claim 100% while bytes are still outstanding.
            percent = min(percent, 99)
        return float(percent)

    @property
    def is_busy(self) -> bool:
        return self.phase in (PHASE_LOADING_MODEL, PHASE_SCANNING)


@dataclass(frozen=True, slots=True)
class _ScanRequest:
    query: Path
    upcoming: tuple[Path, ...]
    folders: tuple[Path, ...]
    recursive: bool
    include_cached: bool = False
    exclude_folders: tuple[Path, ...] = ()


def _create_embedder(model_dir: Path, spec: ModelSpec) -> object:
    from .inference import ImageEmbedder

    return ImageEmbedder(model_dir, spec)


def _create_cache() -> object:
    from .embedding_cache import EmbeddingCache

    return EmbeddingCache()


def _create_engine(
    embedder: object,
    cache: object,
    *,
    on_update: Callable[[object], None],
) -> object:
    from .scanning import ScanEngine

    return ScanEngine(
        embedder,
        cache,
        buffer_size=3,
        top_folders=SUGGESTION_LIMIT,
        top_images=10,
        on_update=on_update,
    )


class SuggestionController:
    """Own the CLIP model, embedder and background scans for one window.

    *store*, *ready_check*, *embedder_factory*, *engine_factory* and
    *cache_factory* are injectable so the controller can be tested without a
    display, network access or real ONNX model.
    """

    def __init__(
        self,
        on_update: Callable[[SuggestionUpdate], None] | None = None,
        *,
        store: ModelStore | None = None,
        spec: ModelSpec | None = None,
        ready_check: Callable[[], bool] | None = None,
        embedder_factory: Callable[[Path, ModelSpec], object] | None = None,
        engine_factory: Callable[..., object] | None = None,
        cache_factory: Callable[[], object] | None = None,
    ) -> None:
        self._on_update = on_update
        self._store = store
        self._spec = spec if spec is not None else default_embedder()
        self._ready_check = ready_check or ml_env.current_ready
        self._embedder_factory = embedder_factory or _create_embedder
        self._engine_factory = engine_factory or _create_engine
        self._cache_factory = cache_factory or _create_cache

        self._lock = threading.RLock()
        self._closed = False
        self._runtime_ready: bool | None = None
        self._request: _ScanRequest | None = None
        # The request whose scan currently owns the engine.  Snapshots are
        # only accepted from that request, so a scan for an old image or an
        # old destination set cannot leak into the UI after a change.
        self._active_request: _ScanRequest | None = None
        self._last_update: SuggestionUpdate | None = None
        self._update_sequence = 0
        self._scan_token = 0
        # Destructive maintenance (clear/remove) blocks new requests and
        # prevents a scan or load from starting until it finishes.
        self._maintenance = False

        self._embedder: object | None = None
        self._embedder_loading = False
        self._load_thread: threading.Thread | None = None
        self._engine: object | None = None
        # One cache instance is shared by every scan and maintenance action so
        # they all use the same lock and see the same files.
        self._cache: object | None = None

        self._download_event: threading.Event | None = None
        self._download_thread: threading.Thread | None = None
        self._last_downloaded = 0
        self._last_download_total = 0
        self._download_speed: float | None = None
        self._download_sample_time: float | None = None
        self._download_sample_bytes: int | None = None
        self._download_error = False

    # -- Public API -------------------------------------------------------

    def request_scan(
        self,
        query: Path,
        *,
        upcoming: Sequence[Path] = (),
        folders: Sequence[Path],
        recursive: bool = True,
        include_cached: bool = False,
        exclude_folders: Sequence[Path] = (),
    ) -> bool:
        """Request suggestions for *query*.

        The request is remembered while the model downloads or loads, then
        the scan starts automatically.  Replacing the request cancels any
        scan that is still running.  With *include_cached* the scan also
        suggests leaf folders from the whole embedding cache, excluding the
        source subtree, its ancestors, *exclude_folders* and their ancestors.
        Returns ``False`` when the controller is closed or destructive
        maintenance is active; in that case the request is ignored rather
        than allowed to start a scan.
        """

        request = _ScanRequest(
            query=Path(query),
            upcoming=tuple(Path(path) for path in upcoming),
            folders=tuple(Path(folder) for folder in folders),
            recursive=bool(recursive),
            include_cached=bool(include_cached),
            exclude_folders=tuple(Path(folder) for folder in exclude_folders),
        )
        with self._lock:
            if self._closed or self._maintenance:
                return False
            self._request = request
            self._active_request = None
            self._scan_token += 1
            engine = self._engine
        if engine is not None:
            engine.cancel()
        self._advance()
        return True

    def cancel_scan(self) -> None:
        """Cancel the running scan but keep the request and embedder."""

        with self._lock:
            engine = self._engine
            self._active_request = None
            self._scan_token += 1
        if engine is not None:
            engine.cancel()

    def clear_request(self) -> None:
        """Forget the pending request and cancel any scan for it.

        This is used when the UI no longer wants suggestions at all (the
        folder was closed, everything was sorted, or a new request is about
        to replace it).  Unlike :meth:`cancel_scan`, a model load or download
        that is still in progress will not start a scan for the old request
        when it finishes.
        """

        with self._lock:
            self._request = None
            self._active_request = None
            self._scan_token += 1
            engine = self._engine
        if engine is not None:
            engine.cancel()

    def download_model(self) -> bool:
        """Start an explicit model download.  Returns False if one is active."""

        with self._lock:
            if self._closed:
                return False
            if (
                self._download_thread is not None
                and self._download_thread.is_alive()
            ):
                return False
            self._last_downloaded = 0
            self._last_download_total = self._spec.size_bytes
            self._download_speed = None
            self._download_sample_time = None
            self._download_sample_bytes = None
            request = self._request
        # Emit before the worker thread exists.  A concurrent close can then
        # never observe a created-but-not-yet-started thread (which would
        # make close(wait=True) try to join it and raise RuntimeError).
        self._emit(
            SuggestionUpdate(
                phase=PHASE_LOADING_MODEL,
                query=request.query if request is not None else None,
                message=f"Downloading {self._spec.label}…",
                download_total=self._spec.size_bytes,
            )
        )
        with self._lock:
            if self._closed:
                return False
            if (
                self._download_thread is not None
                and self._download_thread.is_alive()
            ):
                return False
            event = threading.Event()
            self._download_event = event
            self._download_error = False
            thread = threading.Thread(
                target=self._download_worker,
                args=(event,),
                name="fanart-sort-clip-download",
                daemon=True,
            )
            self._download_thread = thread
            # Start while holding the lock so close() can never capture an
            # unstarted thread.
            try:
                thread.start()
            except Exception as exc:  # noqa: BLE001 - surfaced as a UI state
                self._download_thread = None
                self._download_event = None
                self._download_error = True
                start_error = exc
            else:
                start_error = None
        if start_error is not None:
            self._emit(
                SuggestionUpdate(
                    phase=PHASE_ERROR,
                    query=request.query if request is not None else None,
                    message=(
                        "Couldn't download the CLIP model.\n"
                        + str(start_error)
                    ),
                    errors=(str(start_error),),
                )
            )
            return False
        return True

    def cancel_download(self) -> None:
        """Ask the model download worker to stop; partial files are kept."""

        with self._lock:
            if self._closed:
                return
            event = self._download_event
            request = self._request
        if event is None:
            return
        event.set()
        self._emit(
            SuggestionUpdate(
                phase=PHASE_MODEL_MISSING,
                query=request.query if request is not None else None,
                message=(
                    "Download cancelled. Manual sorting still works."
                ),
            )
        )

    def retry(self) -> None:
        """Re-check the runtime/model state and retry loading or scanning."""

        with self._lock:
            if self._closed:
                return
            self._runtime_ready = None
            retry_download = self._download_error
            self._download_error = False
        if retry_download:
            # The previous explicit download failed; retry that operation
            # instead of only moving to the model-missing state.
            self.download_model()
            return
        self._advance()

    def close(self, *, wait: bool = False) -> None:
        """Cancel all work and release the model.

        The default is non-blocking: a daemon thread waits for the scan to
        stop and then closes the embedder, so the GTK main loop is never
        blocked while an image is being embedded.  Tests and one-shot callers
        can pass ``wait=True``.
        """

        with self._lock:
            if self._closed:
                return
            self._closed = True
            event = self._download_event
            engine = self._engine
            embedder = self._embedder
            load_thread = self._load_thread
            download_thread = self._download_thread
            self._engine = None
            self._embedder = None
        if event is not None:
            event.set()

        if wait:
            self._dispose(engine, embedder)
            for thread in (load_thread, download_thread):
                if (
                    thread is not None
                    and thread is not threading.current_thread()
                ):
                    thread.join(timeout=5.0)
            return

        cleanup = threading.Thread(
            target=self._dispose,
            args=(engine, embedder),
            name="fanart-sort-clip-cleanup",
            daemon=True,
        )
        cleanup.start()

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def last_update(self) -> SuggestionUpdate | None:
        """The most recent status emitted, for late-attaching UIs."""

        with self._lock:
            return self._last_update

    @property
    def model_installed(self) -> bool:
        """True when every file of the CLIP model is present."""

        return self._model_is_installed()

    @property
    def model_size_label(self) -> str:
        """The catalog size of the CLIP model, e.g. ``89.1 MB``."""

        return self._spec.size_label

    @property
    def is_busy(self) -> bool:
        """True while a scan, model load or download is in progress."""

        with self._lock:
            loading = self._embedder_loading
            download = (
                self._download_thread is not None
                and self._download_thread.is_alive()
            )
            engine = self._engine
            active = self._active_request
            last = self._last_update
        if loading or download:
            return True
        if active is not None and (
            last is None
            or last.phase in (PHASE_LOADING_MODEL, PHASE_SCANNING)
        ):
            return True
        if engine is not None:
            running = getattr(engine, "is_running", None)
            if callable(running):
                try:
                    running = running()
                except Exception:  # noqa: BLE001 - treat as busy for safety
                    return True
            if isinstance(running, bool):
                return running
        return False

    @property
    def model_busy(self) -> bool:
        """True while the model itself is being downloaded or loaded.

        A scan is not included: it can safely be cancelled by maintenance
        actions, which wait for the worker to stop.
        """

        with self._lock:
            loading = self._embedder_loading
            download = (
                self._download_thread is not None
                and self._download_thread.is_alive()
            )
        return loading or download

    @property
    def is_maintaining(self) -> bool:
        """True while clear/remove maintenance blocks new scans and loads."""

        with self._lock:
            return self._maintenance

    @property
    def cache_root(self) -> Path:
        """The embedding cache directory used by this controller."""

        return Path(self._cache_or_default().root)

    @property
    def model_root(self) -> Path:
        """The model store directory used by this controller."""

        return Path(self._store_or_default().root)

    def cache_stats(self) -> object:
        """Return cache entry/size statistics for the current model."""

        return self._cache_or_default().stats(self._spec.id)

    def prune_cache(self) -> int:
        """Remove stale cache entries and return how many disappeared."""

        try:
            removed = self._cache_or_default().prune(self._spec.id)
        except Exception:
            # A partial prune can leave the memoized corpus stale.
            self.invalidate_cache_corpus()
            raise
        if removed:
            self.invalidate_cache_corpus()
        return removed

    def invalidate_cache_corpus(self) -> None:
        """Forget the engine's memoized whole-cache corpus, if one exists."""

        with self._lock:
            engine = self._engine
        if engine is None:
            return
        invalidate = getattr(engine, "invalidate_cache_corpus", None)
        if not callable(invalidate):
            return
        try:
            invalidate()
        except Exception as exc:  # noqa: BLE001 - cache hints are best effort
            ml_env.log(f"cannot invalidate cache corpus: {exc}")

    def relocate_cached_image(
        self, source: Path, destination: Path
    ) -> bool:
        """Move one image's cache entry after the UI moved the file.

        Returns ``True`` when a usable entry was relocated.  Every failure
        (missing entry, unreadable cache, disappearing destination) is
        swallowed so a move can never fail because of CLIP bookkeeping.
        """

        try:
            cache = self._cache_or_default()
            relocate = getattr(cache, "relocate", None)
            if not callable(relocate):
                return False
            vector = relocate(
                self._spec.id, Path(source), Path(destination)
            )
            if vector is None:
                return False
            with self._lock:
                engine = self._engine
            if engine is not None:
                note = getattr(engine, "note_relocated_image", None)
                if callable(note):
                    try:
                        note(Path(source), Path(destination), vector)
                    except Exception as exc:  # noqa: BLE001 - best effort
                        ml_env.log(f"cannot update cache corpus memo: {exc}")
                else:
                    self.invalidate_cache_corpus()
            return True
        except Exception as exc:  # noqa: BLE001 - never crash a move
            ml_env.log(f"cannot relocate cached image: {exc}")
            return False

    def clear_cache(self) -> None:
        """Stop the current scan, then clear this model's embedding cache.

        The request is forgotten first so a finishing scan cannot repopulate
        the cache or start another scan.  No rescan is started afterwards.
        """

        with self._lock:
            if self._closed or self._maintenance:
                return
            self._maintenance = True
            self._request = None
            self._active_request = None
            self._scan_token += 1
            engine = self._engine
        try:
            cache = self._cache_or_default()
            self._stop_scan(engine)
            cache.clear(self._spec.id)
        finally:
            # Even a partially failed clear makes the memoized corpus stale.
            self.invalidate_cache_corpus()
            with self._lock:
                self._maintenance = False

    def remove_model(self) -> str:
        """Remove the installed CLIP model and switch to model-missing.

        Returns :data:`REMOVE_MODEL_REMOVED`,
        :data:`REMOVE_MODEL_NOT_INSTALLED` or :data:`REMOVE_MODEL_BUSY`.
        Deletion failures are re-raised after the still-installed model is
        reloaded, so the controller stays usable.
        """

        with self._lock:
            if self._closed or self._maintenance:
                return REMOVE_MODEL_BUSY
            if self._embedder_loading:
                return REMOVE_MODEL_BUSY
            if (
                self._download_thread is not None
                and self._download_thread.is_alive()
            ):
                return REMOVE_MODEL_BUSY
            if not self._model_is_installed():
                return REMOVE_MODEL_NOT_INSTALLED
            query = self._request.query if self._request is not None else None
            saved_request = self._request
            self._maintenance = True
            self._request = None
            self._active_request = None
            self._scan_token += 1
            engine = self._engine
            embedder = self._embedder
            self._engine = None
            self._embedder = None

        removed = False
        try:
            self._dispose(engine, embedder)
            removed = bool(self._store_or_default().remove(self._spec))
        except Exception:
            # The model is still installed.  Restore the request and let the
            # controller reload it instead of leaving a dead panel.
            with self._lock:
                self._maintenance = False
                self._request = saved_request
                self._active_request = None
                self._scan_token += 1
            if saved_request is not None:
                self._advance()
            else:
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_READY,
                        message=(
                            "The CLIP model is still installed. "
                            "Rescan files to rebuild suggestions."
                        ),
                        complete=True,
                    )
                )
            raise
        else:
            with self._lock:
                self._maintenance = False
            if removed:
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_MODEL_MISSING,
                        query=query,
                        message=(
                            f"The CLIP model ({self._spec.size_label}) is not "
                            "installed yet. Manual sorting still works."
                        ),
                    )
                )
                return REMOVE_MODEL_REMOVED
            # The directory disappeared between the installed check and the
            # removal.  The model is genuinely absent now.
            self._emit(
                SuggestionUpdate(
                    phase=PHASE_MODEL_MISSING,
                    query=query,
                    message=(
                        f"The CLIP model ({self._spec.size_label}) is not "
                        "installed yet. Manual sorting still works."
                    ),
                )
            )
            return REMOVE_MODEL_NOT_INSTALLED

    def verify_model(self) -> list[str]:
        """Hash the installed model files and return any problems."""

        return self._store_or_default().verify(self._spec)

    # -- State machine ----------------------------------------------------

    def _advance(self) -> bool:
        """Advance the pending request, or return False if nothing ran."""

        with self._lock:
            if self._closed or self._maintenance:
                return False
            request = self._request
            if request is None:
                return False
            embedder = self._embedder
            loading = self._embedder_loading
            download_active = (
                self._download_thread is not None
                and self._download_thread.is_alive()
            )
            download_cancelled = (
                self._download_event is not None
                and self._download_event.is_set()
            )
            downloading = download_active and not download_cancelled
            downloaded = self._last_downloaded
            download_total = self._last_download_total
            download_speed = self._download_speed

        if not self._runtime_is_ready():
            self._emit(
                SuggestionUpdate(
                    phase=PHASE_RUNTIME_MISSING,
                    query=request.query,
                    message=(
                        "CLIP suggestions need the optional ML runtime.\n"
                        + ml_env.install_hint()
                        + "\nManual sorting still works."
                    ),
                ),
                request=request,
            )
            return True

        if not self._model_is_installed():
            if downloading:
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_LOADING_MODEL,
                        query=request.query,
                        message="Downloading CLIP model…",
                        downloaded=downloaded,
                        download_total=download_total,
                        download_speed=download_speed,
                    ),
                    request=request,
                )
            else:
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_MODEL_MISSING,
                        query=request.query,
                        message=(
                            f"The CLIP model ({self._spec.size_label}) is not "
                            "installed yet. Manual sorting still works."
                        ),
                    ),
                    request=request,
                )
            return True

        if embedder is None:
            if downloading or loading:
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_LOADING_MODEL,
                        query=request.query,
                        message="Loading CLIP model…",
                        # Downloads may have finished in this session.  Their
                        # last progress snapshot must not make a model load
                        # look like an active download.
                        downloaded=downloaded if downloading else 0,
                        download_total=download_total if downloading else 0,
                        download_speed=(
                            download_speed if downloading else None
                        ),
                    ),
                    request=request,
                )
            else:
                return self._start_load(request)
            return True

        self._start_scan(request)
        return True

    def _runtime_is_ready(self) -> bool:
        with self._lock:
            cached = self._runtime_ready
            if cached is not None:
                return cached
            check = self._ready_check
        try:
            ready = bool(check())
        except Exception:  # noqa: BLE001 - a broken probe means unavailable
            ready = False
        with self._lock:
            if self._closed:
                return False
            self._runtime_ready = ready
        return ready

    def _model_is_installed(self) -> bool:
        try:
            return bool(self._store_or_default().is_installed(self._spec))
        except Exception:  # noqa: BLE001 - unreadable store means unavailable
            return False

    def _store_or_default(self) -> ModelStore:
        with self._lock:
            if self._store is None:
                self._store = ModelStore()
            return self._store

    def _cache_or_default(self) -> object:
        with self._lock:
            if self._cache is None:
                self._cache = self._cache_factory()
            return self._cache

    # -- Model loading ----------------------------------------------------

    def _start_load(self, request: _ScanRequest) -> bool:
        with self._lock:
            if (
                self._closed
                or self._maintenance
                or self._embedder is not None
                or self._embedder_loading
            ):
                return False
            # Reserve the load before emitting so a second concurrent
            # _advance() cannot emit a late "loading" update after this load
            # has already finished and a scan is running.
            self._embedder_loading = True
        # Emit before the worker thread is registered/started; see
        # download_model() for why this ordering matters to close(wait=True).
        self._emit(
            SuggestionUpdate(
                phase=PHASE_LOADING_MODEL,
                query=request.query,
                message="Loading CLIP model…",
            ),
            request=request,
        )
        try:
            with self._lock:
                if self._closed or self._maintenance:
                    self._embedder_loading = False
                    return False
                thread = threading.Thread(
                    target=self._load_worker,
                    name="fanart-sort-clip-load",
                    daemon=True,
                )
                self._load_thread = thread
                # Start while holding the lock so close() can never capture
                # an unstarted thread.
                thread.start()
        except Exception as exc:  # noqa: BLE001 - surfaced as a UI state
            with self._lock:
                self._embedder_loading = False
                self._load_thread = None
            self._emit(
                SuggestionUpdate(
                    phase=PHASE_ERROR,
                    query=request.query,
                    message="Couldn't load the CLIP model.\n" + str(exc),
                    errors=(str(exc),),
                ),
                request=request,
            )
            return True
        return True

    def _load_worker(self) -> None:
        embedder: object | None = None
        try:
            model_dir = self._store_or_default().model_dir(self._spec)
            embedder = self._embedder_factory(model_dir, self._spec)
            load = getattr(embedder, "load", None)
            if callable(load):
                load()
        except Exception as exc:  # noqa: BLE001 - surfaced as a UI state
            with self._lock:
                self._embedder_loading = False
                closed = self._closed
            self._safe_close(embedder)
            if not closed:
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_ERROR,
                        message=(
                            "Couldn't load the CLIP model.\n" + str(exc)
                        ),
                        errors=(str(exc),),
                    )
                )
            return

        with self._lock:
            self._embedder_loading = False
            if self._closed:
                discard = True
            else:
                discard = False
                self._embedder = embedder
        if discard:
            self._safe_close(embedder)
            return
        self._advance()

    # -- Scanning ---------------------------------------------------------

    def _start_scan(self, request: _ScanRequest) -> None:
        with self._lock:
            if (
                self._closed
                or self._maintenance
                or self._request is not request
            ):
                return
            token = self._scan_token
            embedder = self._embedder
            engine = self._engine
        if embedder is None:
            return

        if engine is None:
            try:
                cache = self._cache_or_default()
                engine = self._engine_factory(
                    embedder,
                    cache,
                    on_update=self._on_snapshot,
                )
            except Exception as exc:  # noqa: BLE001 - surfaced as a UI state
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_ERROR,
                        query=request.query,
                        message=(
                            "Couldn't start CLIP scanning.\n" + str(exc)
                        ),
                        errors=(str(exc),),
                    ),
                    request=request,
                )
                return
            new_engine = engine
            with self._lock:
                if (
                    self._closed
                    or self._maintenance
                    or self._request is not request
                    or self._scan_token != token
                ):
                    keep = False
                elif self._engine is None:
                    self._engine = engine
                    keep = True
                else:  # another caller won the race
                    engine = self._engine
                    keep = False
            if not keep:
                # The engine we just built is not the one that will be used.
                self._safe_close(new_engine)
                with self._lock:
                    if (
                        self._closed
                        or self._maintenance
                        or self._request is not request
                        or self._scan_token != token
                    ):
                        return

        with self._lock:
            if (
                self._closed
                or self._maintenance
                or self._request is not request
                or self._scan_token != token
                or self._active_request is request
            ):
                return
            self._active_request = request
        self._emit(
            SuggestionUpdate(
                phase=PHASE_SCANNING,
                query=request.query,
                message="Scanning images…",
            ),
            request=request,
            require_active=True,
        )
        try:
            with self._lock:
                if (
                    self._closed
                    or self._maintenance
                    or self._request is not request
                    or self._scan_token != token
                    or self._active_request is not request
                ):
                    return
                if request.include_cached:
                    engine.start(
                        request.query,
                        upcoming=request.upcoming,
                        folders=request.folders,
                        recursive=request.recursive,
                        include_cached=True,
                        exclude_folders=request.exclude_folders,
                    )
                else:
                    # Keep the pre-feature call shape when whole-cache
                    # suggestions are off.  Besides matching the old request
                    # exactly, this keeps injected test engines written
                    # against the old signature working.
                    engine.start(
                        request.query,
                        upcoming=request.upcoming,
                        folders=request.folders,
                        recursive=request.recursive,
                    )
                self._active_request = request
        except Exception as exc:  # noqa: BLE001 - surfaced as a UI state
            with self._lock:
                if self._active_request is request:
                    self._active_request = None
            self._emit(
                SuggestionUpdate(
                    phase=PHASE_ERROR,
                    query=request.query,
                    message="Couldn't start CLIP scanning.\n" + str(exc),
                    errors=(str(exc),),
                ),
                request=request,
            )

    @staticmethod
    def _snapshot_folders_allowed(
        request: _ScanRequest, raw_matches: Sequence[object]
    ) -> bool:
        """Reject folders that the current request may not suggest."""

        if not request.include_cached:
            allowed_folders = set(request.folders)
            for match in raw_matches:
                match_folder = getattr(match, "folder", None)
                if match_folder is None:
                    return False
                try:
                    match_path = Path(match_folder)
                except (TypeError, ValueError):
                    return False
                if match_path not in allowed_folders:
                    return False
            return True

        source = resolve_path(request.query.parent)
        query_path = resolve_path(request.query)
        excluded = [
            resolve_path(folder) for folder in request.exclude_folders
        ]
        for match in raw_matches:
            match_folder = getattr(match, "folder", None)
            if match_folder is None:
                return False
            try:
                folder = Path(match_folder).resolve()
            except (TypeError, ValueError, OSError, RuntimeError):
                return False
            # The query image itself is not a folder candidate.
            if folder == query_path:
                return False
            # The source folder and its whole subtree.
            if folder == source or source in folder.parents:
                return False
            # Every ancestor of the source folder.
            if folder in source.parents:
                return False
            # The destination root(s) and their ancestors.  Descendants are
            # allowed.
            for root in excluded:
                if folder == root or folder in root.parents:
                    return False
        return True

    def _on_snapshot(self, snapshot: object) -> None:
        with self._lock:
            if self._closed:
                return
            request = self._active_request
            current = self._request
        if request is None or current is None or current != request:
            # The request changed (or the scan was cancelled) after this
            # worker started.  Its snapshot describes another image/folder
            # set and must not be shown.
            return

        snapshot_query = getattr(snapshot, "query", None)
        if snapshot_query is None:
            return
        try:
            snapshot_query_path = Path(snapshot_query)
        except (TypeError, ValueError):
            return
        if snapshot_query_path != request.query:
            # A scan for an older image or destination is stale.
            return

        try:
            raw_matches = tuple(
                getattr(snapshot, "matches", ()) or ()
            )[:SUGGESTION_LIMIT]
        except TypeError:
            return
        if not self._snapshot_folders_allowed(request, raw_matches):
            # The old scan ranked a folder that is no longer a destination
            # (or returned malformed data).
            return

        coverage = getattr(snapshot, "coverage", None)
        try:
            embedded = int(getattr(coverage, "embedded", 0) or 0)
            total = int(getattr(coverage, "total", 0) or 0)
            complete = bool(getattr(coverage, "complete", False))
            errors = tuple(getattr(coverage, "errors", ()) or ())
        except (TypeError, ValueError):
            return
        query_error = getattr(snapshot, "query_error", None)

        if query_error is not None:
            self._emit(
                SuggestionUpdate(
                    phase=PHASE_QUERY_ERROR,
                    query=request.query,
                    embedded=embedded,
                    total=total,
                    errors=errors,
                    query_error=str(query_error),
                    message=(
                        "Couldn't analyze this image. "
                        "Manual sorting still works."
                    ),
                ),
                request=request,
                require_active=True,
            )
            return

        matches = []
        try:
            for match in raw_matches:
                matches.append(
                    SuggestionMatch(
                        folder=Path(match.folder),
                        score=float(match.score),
                        best_image=(
                            Path(match.best_image)
                            if getattr(match, "best_image", None) is not None
                            else None
                        ),
                        best_score=float(
                            getattr(match, "best_score", 0.0)
                        ),
                        image_count=int(
                            getattr(match, "image_count", 0) or 0
                        ),
                    )
                )
        except (AttributeError, TypeError, ValueError):
            # A malformed match must be ignored rather than kill the worker.
            return
        matches = tuple(matches)

        if complete:
            phase = PHASE_READY
            word = "image" if total == 1 else "images"
            message = f"Scanned {total} {word}."
        else:
            phase = PHASE_SCANNING
            word = "image" if total == 1 else "images"
            message = (
                f"Scanning {embedded} of {total} {word}…"
                if total > 0
                else "Scanning images…"
            )
        self._emit(
            SuggestionUpdate(
                phase=phase,
                query=request.query,
                matches=matches,
                embedded=embedded,
                total=total,
                errors=errors,
                message=message,
                complete=complete,
            ),
            request=request,
            require_active=True,
        )

    # -- Download ---------------------------------------------------------

    def _download_worker(self, event: threading.Event) -> None:
        try:
            self._store_or_default().ensure(
                self._spec,
                progress=self._on_download_progress,
                cancel=event,
            )
        except DownloadCancelled:
            with self._lock:
                closed = self._closed
                self._download_event = None
                self._download_thread = None
                self._download_error = False
            if not closed:
                # Always publish a fresh terminal update.  A progress callback
                # may have slipped a loading update in after cancel_download()
                # already reported the cancellation.
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_MODEL_MISSING,
                        message=(
                            "Download cancelled. Manual sorting still works."
                        ),
                    )
                )
            return
        except Exception as exc:  # noqa: BLE001 - surfaced as a UI state
            with self._lock:
                closed = self._closed
                self._download_event = None
                self._download_thread = None
                self._download_error = not closed
            if not closed:
                self._emit(
                    SuggestionUpdate(
                        phase=PHASE_ERROR,
                        message=(
                            "Couldn't download the CLIP model.\n" + str(exc)
                        ),
                        errors=(str(exc),),
                    )
                )
            return

        with self._lock:
            closed = self._closed
            self._download_event = None
            self._download_thread = None
            self._download_error = False
        if closed:
            return
        if self._advance():
            return
        # The request was cleared, or maintenance started after the worker
        # snapshot.  Replace any stale progress update with a terminal one.
        self._emit(
            SuggestionUpdate(
                phase=PHASE_READY,
                message=(
                    "CLIP model installed. "
                    "Rescan files to rebuild suggestions."
                ),
                complete=True,
            )
        )

    def _on_download_progress(self, progress: DownloadProgress) -> None:
        downloaded = int(getattr(progress, "overall_downloaded", 0) or 0)
        total = int(getattr(progress, "overall_total", 0) or 0)
        now = time.monotonic()
        with self._lock:
            if self._closed:
                return
            event = self._download_event
            if event is None or event.is_set():
                # The user cancelled while a chunk was in flight.  A late
                # progress callback must not overwrite the cancel message.
                return

            previous_time = self._download_sample_time
            previous_bytes = self._download_sample_bytes
            if previous_time is None or previous_bytes is None:
                self._download_sample_time = now
                self._download_sample_bytes = downloaded
            elif downloaded < previous_bytes:
                # A resumed download restarted from an earlier offset.
                self._download_speed = None
                self._download_sample_time = now
                self._download_sample_bytes = downloaded
            else:
                elapsed = now - previous_time
                if elapsed > 0:
                    instant = (downloaded - previous_bytes) / elapsed
                    if self._download_speed is None:
                        self._download_speed = instant
                    else:
                        # A short EMA keeps the readout from jumping around
                        # between chunks while still reacting to real changes.
                        self._download_speed = (
                            0.3 * instant + 0.7 * self._download_speed
                        )
                    self._download_sample_time = now
                    self._download_sample_bytes = downloaded

            self._last_downloaded = downloaded
            self._last_download_total = total
            speed = self._download_speed
            request = self._request
        message = "Downloading CLIP model…"
        if total > 0:
            message = (
                f"Downloading CLIP model… {human_size(downloaded)} of "
                f"{human_size(total)}"
            )
        self._emit(
            SuggestionUpdate(
                phase=PHASE_LOADING_MODEL,
                query=request.query if request is not None else None,
                message=message,
                downloaded=downloaded,
                download_total=total,
                download_speed=speed,
            )
        )

    # -- Helpers ----------------------------------------------------------

    def _emit(
        self,
        update: SuggestionUpdate,
        *,
        request: _ScanRequest | None = None,
        require_active: bool = False,
    ) -> None:
        with self._lock:
            if self._closed:
                # A worker may race a close(); never call back into a UI that
                # is already being torn down.
                return
            if request is not None and (
                self._request is not request
                or (require_active and self._active_request is not request)
            ):
                # The scan this update belongs to has been replaced or
                # cancelled while it was being prepared.
                return
            self._update_sequence += 1
            update = replace(update, sequence=self._update_sequence)
            self._last_update = update
        callback = self._on_update
        if callback is None:
            return
        try:
            callback(update)
        except Exception as exc:  # noqa: BLE001 - never kill the worker thread
            ml_env.log(f"suggestion callback failed: {exc}")

    @staticmethod
    def _stop_scan(engine: object | None) -> None:
        """Cancel *engine* and wait for its worker, tolerating older fakes."""

        if engine is None:
            return
        cancel = getattr(engine, "cancel", None)
        if callable(cancel):
            try:
                cancel(wait=True)
                return
            except TypeError:
                pass
            except Exception:  # noqa: BLE001 - cleanup is best effort
                pass
            try:
                cancel()
            except Exception:  # noqa: BLE001 - cleanup is best effort
                pass
        wait = getattr(engine, "wait", None)
        if callable(wait):
            try:
                wait()
            except Exception:  # noqa: BLE001 - cleanup is best effort
                pass

    @staticmethod
    def _safe_close(target: object | None) -> None:
        if target is None:
            return
        close = getattr(target, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - cleanup is best effort
                pass

    def _dispose(self, engine: object | None, embedder: object | None) -> None:
        if engine is not None:
            close = getattr(engine, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - cleanup is best effort
                    pass
        self._safe_close(embedder)
