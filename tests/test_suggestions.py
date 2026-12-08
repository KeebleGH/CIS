import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import fanartsort.suggestions as suggestions_module
from fanartsort.model_store import DownloadCancelled
from fanartsort.suggestions import (
    PHASE_ERROR,
    PHASE_LOADING_MODEL,
    PHASE_MODEL_MISSING,
    PHASE_QUERY_ERROR,
    PHASE_READY,
    PHASE_RUNTIME_MISSING,
    PHASE_SCANNING,
    REMOVE_MODEL_BUSY,
    REMOVE_MODEL_NOT_INSTALLED,
    REMOVE_MODEL_REMOVED,
    SuggestionController,
    SuggestionUpdate,
)


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("timed out waiting for the controller")


def make_snapshot(
    query,
    *,
    matches=(),
    embedded=0,
    total=0,
    complete=False,
    query_error=None,
    errors=(),
):
    return SimpleNamespace(
        query=Path(query),
        matches=tuple(matches),
        coverage=SimpleNamespace(
            embedded=embedded,
            total=total,
            complete=complete,
            errors=tuple(errors),
        ),
        query_error=query_error,
    )


def make_match(folder, score, *, best_image=None, count=2):
    return SimpleNamespace(
        folder=Path(folder),
        score=score,
        best_image=Path(best_image) if best_image is not None else None,
        best_score=score,
        image_count=count,
    )


class FakeStore:
    def __init__(self, *, installed=False):
        self.installed = installed
        self.ensure_calls = 0
        self.model_dir_calls = 0
        self.removed = 0
        self.verify_problems = []
        self.root = (
            Path(tempfile.gettempdir()) / "fanart-sort-test-models"
        )

    def is_installed(self, _spec):
        return self.installed

    def model_dir(self, spec):
        self.model_dir_calls += 1
        return self.root / spec.id

    def verify(self, _spec):
        return list(self.verify_problems)

    def remove(self, _spec):
        self.removed += 1
        was_installed = self.installed
        self.installed = False
        return was_installed

    def ensure(self, spec, progress=None, cancel=None):
        self.ensure_calls += 1
        if progress is not None:
            progress(
                SimpleNamespace(
                    overall_downloaded=spec.size_bytes // 2,
                    overall_total=spec.size_bytes,
                )
            )
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("cancelled")
        self.installed = True
        if progress is not None:
            progress(
                SimpleNamespace(
                    overall_downloaded=spec.size_bytes,
                    overall_total=spec.size_bytes,
                )
            )
        return self.model_dir(spec)


class BlockingStore(FakeStore):
    def __init__(self):
        super().__init__(installed=False)
        self.started = threading.Event()

    def ensure(self, _spec, progress=None, cancel=None):
        self.ensure_calls += 1
        self.started.set()
        while cancel is None or not cancel.is_set():
            time.sleep(0.01)
        raise DownloadCancelled("cancelled")


class FlakyStore(FakeStore):
    def __init__(self, failures=1):
        super().__init__(installed=False)
        self.failures = failures

    def ensure(self, spec, progress=None, cancel=None):
        if self.failures:
            self.ensure_calls += 1
            self.failures -= 1
            raise RuntimeError("network down")
        return super().ensure(spec, progress=progress, cancel=cancel)


class FailingRemoveStore(FakeStore):
    def __init__(self):
        super().__init__(installed=True)
        self.remove_attempts = 0

    def remove(self, _spec):
        self.remove_attempts += 1
        raise RuntimeError("cannot remove model files")


class LateProgressStore(FakeStore):
    """Wait for the test before reporting progress, then cancel."""

    def __init__(self):
        super().__init__(installed=False)
        self.started = threading.Event()
        self.send_progress = threading.Event()
        self.finished = threading.Event()

    def ensure(self, spec, progress=None, cancel=None):
        self.ensure_calls += 1
        self.started.set()
        self.send_progress.wait(5)
        if progress is not None:
            progress(
                SimpleNamespace(
                    overall_downloaded=spec.size_bytes,
                    overall_total=spec.size_bytes,
                )
            )
        self.finished.set()
        raise DownloadCancelled("cancelled")


class ManualStore(FakeStore):
    """Ignore cancellation until the test explicitly releases the worker."""

    def __init__(self):
        super().__init__(installed=False)
        self.started = threading.Event()
        self.release = threading.Event()

    def ensure(self, _spec, progress=None, cancel=None):
        self.ensure_calls += 1
        self.started.set()
        self.release.wait(5)
        raise DownloadCancelled("cancelled")


class FakeEmbedder:
    def __init__(self):
        self.loaded = False
        self.closed = False

    def load(self):
        self.loaded = True

    def close(self):
        self.closed = True


class FakeCache:
    def __init__(self, root=None):
        self.root = root or (
            Path(tempfile.gettempdir()) / "fanart-sort-test-embeddings"
        )
        self.stats_result = SimpleNamespace(entries=2, bytes=512)
        self.stats_calls = []
        self.prune_calls = []
        self.clear_calls = []
        self.prune_result = 3
        self.remove_under_calls = []
        self.remove_under_result = 1
        self.relocate_calls = []
        self.relocate_result = None
        self.relocate_error = None

    def stats(self, model_id=None):
        self.stats_calls.append(model_id)
        return self.stats_result

    def prune(self, model_id=None):
        self.prune_calls.append(model_id)
        return self.prune_result

    def clear(self, model_id=None):
        self.clear_calls.append(model_id)

    def remove_under(
        self,
        model_id,
        folders,
        *,
        included_folders=(),
        cancel=None,
    ):
        self.remove_under_calls.append(
            {
                "model_id": model_id,
                "folders": tuple(Path(folder) for folder in folders),
                "included_folders": tuple(
                    Path(folder) for folder in included_folders
                ),
                "cancel": cancel,
            }
        )
        return self.remove_under_result

    def relocate(self, model_id, old_path, new_path):
        self.relocate_calls.append(
            (model_id, Path(old_path), Path(new_path))
        )
        if self.relocate_error is not None:
            raise self.relocate_error
        return self.relocate_result


class FakeEngine:
    instances = []

    def __init__(self, embedder, cache, *, on_update=None):
        self.embedder = embedder
        self.cache = cache
        self.on_update = on_update
        self.starts = []
        self.cancel_count = 0
        self.close_count = 0
        FakeEngine.instances.append(self)

    def start(
        self,
        query,
        *,
        upcoming=(),
        folders,
        recursive=True,
        blocked_folders=(),
        included_folders=(),
    ):
        start = {
            "query": Path(query),
            "upcoming": tuple(Path(path) for path in upcoming),
            "folders": tuple(Path(folder) for folder in folders),
            "recursive": recursive,
            "blocked_folders": tuple(
                Path(folder) for folder in blocked_folders
            ),
            "included_folders": tuple(
                Path(folder) for folder in included_folders
            ),
        }
        self.starts.append(start)

    def cancel(self):
        self.cancel_count += 1

    def close(self):
        self.close_count += 1
        self.cancel_count += 1

    def emit(self, snapshot):
        if self.on_update is not None:
            self.on_update(snapshot)


class SuggestionControllerTests(unittest.TestCase):
    def setUp(self):
        FakeEngine.instances = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.query = self.root / "unsorted" / "q1.jpg"
        self.query.parent.mkdir()
        self.query.write_bytes(b"query")
        self.folders = [self.root / "dest" / "A", self.root / "dest" / "B"]
        for folder in self.folders:
            folder.mkdir(parents=True)
        self.updates = []
        self.embedders = []
        self.controllers = []

    def tearDown(self):
        for controller in self.controllers:
            controller.close(wait=True)

    def make_controller(
        self,
        *,
        ready=True,
        installed=True,
        store=None,
        updates=None,
        cache_factory=None,
        engine_factory=FakeEngine,
    ):
        if updates is None:
            updates = self.updates
        store = store if store is not None else FakeStore(installed=installed)

        def embedder_factory(_model_dir, _spec):
            embedder = FakeEmbedder()
            self.embedders.append(embedder)
            return embedder

        controller = SuggestionController(
            updates.append,
            store=store,
            ready_check=lambda: ready,
            embedder_factory=embedder_factory,
            engine_factory=engine_factory,
            cache_factory=cache_factory or object,
        )
        self.controllers.append(controller)
        return controller

    def request(
        self,
        controller,
        query=None,
        folders=None,
    ):
        controller.request_scan(
            self.query if query is None else query,
            upcoming=(self.root / "unsorted" / "q2.jpg",),
            folders=self.folders if folders is None else folders,
            recursive=True,
        )

    def wait_for_engine(self):
        return wait_for(
            lambda: FakeEngine.instances[-1]
            if FakeEngine.instances
            else None
        )

    def test_runtime_missing_reports_setup_hint(self):
        controller = self.make_controller(ready=False, installed=True)

        self.request(controller)

        self.assertEqual(self.updates[-1].phase, PHASE_RUNTIME_MISSING)
        self.assertEqual(self.updates[-1].query, self.query)
        self.assertIn("model_cli setup", self.updates[-1].message)
        self.assertFalse(FakeEngine.instances)

    def test_model_missing_waits_for_explicit_download(self):
        store = FakeStore(installed=False)
        controller = self.make_controller(store=store)

        self.request(controller)

        self.assertEqual(self.updates[-1].phase, PHASE_MODEL_MISSING)
        self.assertIn("Manual sorting still works", self.updates[-1].message)
        self.assertEqual(store.ensure_calls, 0)
        self.assertFalse(FakeEngine.instances)

    def test_download_then_load_and_scan(self):
        store = FakeStore(installed=False)
        controller = self.make_controller(store=store)
        self.request(controller)
        self.assertEqual(self.updates[-1].phase, PHASE_MODEL_MISSING)

        self.assertTrue(controller.download_model())
        engine = self.wait_for_engine()

        self.assertEqual(store.ensure_calls, 1)
        self.assertTrue(self.embedders)
        self.assertTrue(self.embedders[0].loaded)
        self.assertEqual(len(engine.starts), 1)
        start = engine.starts[0]
        self.assertEqual(start["query"], self.query)
        self.assertEqual(start["folders"], tuple(self.folders))
        self.assertEqual(
            start["upcoming"], (self.root / "unsorted" / "q2.jpg",)
        )
        self.assertTrue(start["recursive"])
        self.assertEqual(start["blocked_folders"], ())
        self.assertEqual(start["included_folders"], ())
        self.assertEqual(
            set(start),
            {
                "query",
                "upcoming",
                "folders",
                "recursive",
                "blocked_folders",
                "included_folders",
            },
        )

        phases = [update.phase for update in self.updates]
        self.assertIn(PHASE_LOADING_MODEL, phases)
        self.assertIn(PHASE_SCANNING, phases)
        download_updates = [
            update
            for update in self.updates
            if update.phase == PHASE_LOADING_MODEL
            and update.download_total > 0
        ]
        self.assertTrue(download_updates)
        self.assertIsNotNone(download_updates[-1].download_fraction)

    def test_request_scan_forwards_folder_filters(self):
        controller = self.make_controller()
        excluded = self.folders[0] / "Private"
        included = excluded / "Allowed"

        controller.request_scan(
            self.query,
            folders=self.folders,
            blocked_folders=[excluded],
            included_folders=[included],
        )
        engine = self.wait_for_engine()

        start = engine.starts[0]
        self.assertEqual(start["blocked_folders"], (excluded,))
        self.assertEqual(start["included_folders"], (included,))

    def test_snapshot_rejects_folders_inside_blocked_roots(self):
        controller = self.make_controller()
        excluded = self.folders[0] / "Private"
        included = excluded / "Allowed"
        included.mkdir(parents=True)
        controller.request_scan(
            self.query,
            folders=self.folders,
            blocked_folders=[excluded],
            included_folders=[included],
        )
        engine = self.wait_for_engine()
        self.updates.clear()

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(excluded / "Other", 0.9)],
                embedded=1,
                total=2,
            )
        )
        self.assertEqual(self.updates, [])

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(included, 0.8)],
                embedded=1,
                total=2,
            )
        )
        self.assertEqual(self.updates[-1].matches[0].folder, included)

    def test_snapshot_maps_top_five_and_keeps_raw_scores(self):
        controller = self.make_controller()
        extra_folders = [
            self.root / "dest" / name for name in ("C", "D", "E", "F")
        ]
        for folder in extra_folders:
            folder.mkdir()
        self.request(controller, folders=self.folders + extra_folders)
        engine = self.wait_for_engine()

        matches = [
            make_match(
                self.root / "dest" / "A",
                0.91,
                best_image=self.root / "dest" / "A" / "a1.jpg",
                count=3,
            ),
            make_match(self.root / "dest" / "B", 0.82),
            make_match(self.root / "dest" / "C", 0.73),
            make_match(self.root / "dest" / "D", 0.64),
            make_match(self.root / "dest" / "E", 0.55),
            make_match(self.root / "dest" / "F", 0.46),
        ]
        engine.emit(
            make_snapshot(
                self.query,
                matches=matches,
                embedded=5,
                total=10,
            )
        )

        update = self.updates[-1]
        self.assertEqual(update.phase, PHASE_SCANNING)
        self.assertEqual(len(update.matches), 5)
        self.assertEqual(
            [match.score for match in update.matches],
            [0.91, 0.82, 0.73, 0.64, 0.55],
        )
        self.assertEqual(update.matches[0].folder, self.folders[0])
        self.assertEqual(
            update.matches[0].best_image,
            self.root / "dest" / "A" / "a1.jpg",
        )
        self.assertEqual(update.matches[0].image_count, 3)
        self.assertEqual(update.message, "Scanning 5 of 10 images…")
        self.assertEqual(update.scan_fraction, 0.5)

        engine.emit(
            make_snapshot(
                self.query,
                matches=matches[:2],
                embedded=10,
                total=10,
                complete=True,
            )
        )
        final = self.updates[-1]
        self.assertEqual(final.phase, PHASE_READY)
        self.assertTrue(final.complete)
        self.assertEqual(len(final.matches), 2)
        self.assertEqual(final.message, "Scanned 10 images.")

    def test_stale_snapshot_from_old_query_is_rejected(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        engine.emit(
            make_snapshot(self.query, embedded=1, total=1, complete=True)
        )
        self.assertEqual(self.updates[-1].phase, PHASE_READY)

        other = self.root / "unsorted" / "q2.jpg"
        other.write_bytes(b"other")
        self.updates.clear()
        self.request(controller, query=other)
        self.updates.clear()

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertFalse(
            any(update.query == self.query for update in self.updates)
        )

        engine.emit(
            make_snapshot(
                other,
                matches=[make_match(self.folders[1], 0.8)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates[-1].phase, PHASE_READY)
        self.assertEqual(self.updates[-1].query, other)

    def test_updates_carry_a_monotonic_sequence(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )

        sequences = [update.sequence for update in self.updates]
        self.assertTrue(all(sequence > 0 for sequence in sequences))
        self.assertEqual(sequences, sorted(sequences))
        self.assertEqual(len(set(sequences)), len(sequences))
        self.assertIs(controller.last_update, self.updates[-1])
        self.assertEqual(self.updates[-1].message, "Scanned 1 image.")

    def test_stale_snapshot_from_previous_destination_set_is_rejected(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates[-1].matches[0].folder, self.folders[0])

        new_folder = self.root / "dest" / "C"
        new_folder.mkdir()
        new_folders = [self.folders[1], new_folder]
        self.updates.clear()
        self.request(controller, folders=new_folders)
        count = len(self.updates)

        # The old scan ranked A, which is no longer a destination.
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(len(self.updates), count)

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(new_folder, 0.7)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates[-1].matches[0].folder, new_folder)

    def test_snapshot_accepts_nested_folders_inside_the_requested_tree(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        nested_destination = self.folders[0] / "nested"
        nested_destination.mkdir()

        self.updates.clear()
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(nested_destination, 0.8)],
                embedded=1,
                total=2,
            )
        )
        self.assertEqual(
            self.updates[-1].matches[0].folder, nested_destination
        )

    def test_snapshot_rejects_folders_outside_the_requested_tree(self):
        controller = self.make_controller()
        destination_root = self.root / "dest"
        self.request(controller)
        engine = self.wait_for_engine()
        external = self.root / "elsewhere" / "Leaf"
        external.mkdir(parents=True)

        self.updates.clear()
        rejected = [
            external,  # outside every requested folder (a cache leaf)
            # An ancestor of the requested folders is not equal to or below
            # one, so the allowed-root rule alone rejects it.
            destination_root,
            # This is also an ancestor of the source folder, so it exercises
            # the source-ancestor check as well.
            destination_root.parent,
        ]
        for folder in rejected:
            engine.emit(
                make_snapshot(
                    self.query,
                    matches=[make_match(folder, 0.9)],
                    embedded=1,
                    total=2,
                )
            )
            self.assertEqual(self.updates, [])

    def test_snapshot_rejects_source_tree_and_the_query_path(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        self.updates.clear()

        rejected = [
            self.query.parent,  # the source folder itself
            self.query.parent / "sub",  # inside the source subtree
            self.root,  # ancestor of the source folder
            self.query,  # the query image path itself
        ]
        for folder in rejected:
            engine.emit(
                make_snapshot(
                    self.query,
                    matches=[make_match(folder, 0.9)],
                    embedded=1,
                    total=2,
                )
            )
            self.assertEqual(self.updates, [])

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[1], 0.8)],
                embedded=1,
                total=2,
            )
        )
        self.assertEqual(self.updates[-1].matches[0].folder, self.folders[1])

    def test_snapshot_rejects_source_tree_inside_the_requested_tree(self):
        controller = self.make_controller()
        destination = self.folders[0]
        source = destination / "Unsorted"
        source.mkdir()
        query = source / "q1.jpg"
        query.write_bytes(b"query")
        self.request(controller, query=query, folders=[destination])
        engine = self.wait_for_engine()
        self.updates.clear()

        rejected = [
            destination,  # ancestor of the source inside the requested tree
            source,  # the source folder itself
            source / "sub",  # inside the source subtree
        ]
        for folder in rejected:
            engine.emit(
                make_snapshot(
                    query,
                    matches=[make_match(folder, 0.9)],
                    embedded=1,
                    total=2,
                )
            )
            self.assertEqual(self.updates, [])

        accepted = destination / "Other"
        accepted.mkdir()
        engine.emit(
            make_snapshot(
                query,
                matches=[make_match(accepted, 0.8)],
                embedded=1,
                total=2,
            )
        )
        self.assertEqual(self.updates[-1].matches[0].folder, accepted)

    def test_relocate_cached_image_moves_the_cache_entry(self):
        cache = FakeCache()
        cache.relocate_result = object()
        controller = self.make_controller(cache_factory=lambda: cache)
        self.request(controller)
        self.wait_for_engine()
        source = self.root / "unsorted" / "q1.jpg"
        destination = self.folders[0] / "q1.jpg"

        self.assertTrue(
            controller.relocate_cached_image(source, destination)
        )

        self.assertEqual(
            cache.relocate_calls,
            [("clip-vit-b32", source, destination)],
        )

    def test_relocate_cached_image_is_best_effort(self):
        no_relocate = self.make_controller(
            cache_factory=lambda: SimpleNamespace()
        )
        self.assertFalse(
            no_relocate.relocate_cached_image(
                self.root / "a.jpg", self.root / "b.jpg"
            )
        )

        cache = FakeCache()
        cache.relocate_error = OSError("cache unavailable")
        controller = self.make_controller(cache_factory=lambda: cache)
        self.assertFalse(
            controller.relocate_cached_image(
                self.root / "a.jpg", self.root / "b.jpg"
            )
        )

    def test_rejects_malformed_matches_without_raising(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        external = self.root / "elsewhere" / "Leaf"
        self.updates.clear()

        malformed = [
            object(),
            SimpleNamespace(folder="/tmp/bad\0folder", score=0.9),
            SimpleNamespace(folder=self.query, score=0.9),
            SimpleNamespace(folder=external, score="not a number"),
            SimpleNamespace(folder=external, score=0.5, best_image=object()),
        ]
        for match in malformed:
            engine.emit(
                make_snapshot(
                    self.query,
                    matches=[match],
                    embedded=1,
                    total=2,
                )
            )
            self.assertEqual(self.updates, [])

        engine.emit(
            SimpleNamespace(
                query=self.query,
                matches=42,
                coverage=SimpleNamespace(
                    embedded=0, total=0, complete=False, errors=()
                ),
                query_error=None,
            )
        )
        self.assertEqual(self.updates, [])

        engine.emit(
            SimpleNamespace(
                query=self.query,
                matches=(),
                coverage=SimpleNamespace(
                    embedded="not a number",
                    total=0,
                    complete=False,
                    errors=(),
                ),
                query_error=None,
            )
        )
        self.assertEqual(self.updates, [])

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=2,
            )
        )
        self.assertEqual(self.updates[-1].matches[0].folder, self.folders[0])

    def test_clear_cache_restores_maintenance_when_deleting_fails(self):
        cache = FakeCache()
        controller = self.make_controller(cache_factory=lambda: cache)
        self.request(controller)
        self.wait_for_engine()

        with mock.patch.object(
            cache, "clear", side_effect=OSError("unwritable cache")
        ):
            with self.assertRaises(OSError):
                controller.clear_cache()

        self.assertFalse(controller.is_maintaining)

    def test_cancel_scan_invalidates_in_flight_snapshots(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        self.updates.clear()

        controller.cancel_scan()
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates, [])

        self.request(controller)
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates[-1].phase, PHASE_READY)

    def test_clear_request_forgets_it_until_the_next_request(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()

        controller.clear_request()
        self.updates.clear()
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates, [])

        self.request(controller)
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates[-1].phase, PHASE_READY)
        self.assertEqual(len(engine.starts), 2)

    def test_query_error_is_a_distinct_phase(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()

        engine.emit(
            make_snapshot(
                self.query,
                query_error=f"{self.query}: cannot identify image file",
                errors=(f"{self.query}: cannot identify image file",),
            )
        )

        update = self.updates[-1]
        self.assertEqual(update.phase, PHASE_QUERY_ERROR)
        self.assertEqual(update.query, self.query)
        self.assertIn("Couldn't analyze this image", update.message)
        self.assertEqual(update.matches, ())
        self.assertIn("cannot identify", update.query_error)

    def test_close_cancels_work_and_ignores_later_snapshots(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        embedder = self.embedders[0]

        controller.close(wait=True)

        self.assertTrue(controller.closed)
        self.assertGreaterEqual(engine.cancel_count, 1)
        self.assertEqual(engine.close_count, 1)
        self.assertTrue(embedder.closed)

        count = len(self.updates)
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        controller.request_scan(
            self.query, folders=self.folders, recursive=True
        )
        self.assertEqual(len(self.updates), count)

    def test_cancel_scan_keeps_the_embedder_for_the_next_request(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()
        embedder = self.embedders[0]

        controller.cancel_scan()
        self.assertGreaterEqual(engine.cancel_count, 1)

        self.request(controller)
        self.assertIs(self.embedders[0], embedder)
        self.assertEqual(len(engine.starts), 2)

    def test_cancel_download_reports_model_missing(self):
        store = BlockingStore()
        controller = self.make_controller(store=store)

        self.assertTrue(controller.download_model())
        self.assertTrue(store.started.wait(5))
        controller.cancel_download()

        wait_for(
            lambda: [
                update
                for update in self.updates
                if update.phase == PHASE_MODEL_MISSING
                and "Download cancelled" in (update.message or "")
            ]
        )
        self.assertFalse(FakeEngine.instances)

    def test_late_download_progress_does_not_overwrite_cancellation(self):
        store = LateProgressStore()
        controller = self.make_controller(store=store)

        self.assertTrue(controller.download_model())
        self.assertTrue(store.started.wait(5))
        controller.cancel_download()
        self.assertEqual(self.updates[-1].phase, PHASE_MODEL_MISSING)

        store.send_progress.set()
        self.assertTrue(store.finished.wait(5))
        wait_for(lambda: controller._download_thread is None)

        # The progress callback fired after the cancel must have been dropped.
        self.assertEqual(self.updates[-1].phase, PHASE_MODEL_MISSING)
        self.assertIn("Download cancelled", self.updates[-1].message)

    def test_cancel_download_after_close_does_not_call_back(self):
        store = ManualStore()
        controller = self.make_controller(store=store)

        self.assertTrue(controller.download_model())
        self.assertTrue(store.started.wait(5))
        controller.close(wait=False)

        count = len(self.updates)
        controller.cancel_download()
        self.assertEqual(len(self.updates), count)

        store.release.set()
        wait_for(lambda: controller._download_thread is None)

    def test_close_wait_during_download_start_does_not_join_unstarted_thread(self):
        """close(wait=True) must never capture a thread that has not started."""

        store = FakeStore(installed=False)
        controller = self.make_controller(store=store)
        real_thread = threading.Thread
        reached = threading.Event()
        gate = threading.Event()
        errors = []

        class GatedThread(real_thread):
            def start(self):
                if self.name == "fanart-sort-clip-download":
                    reached.set()
                    if not gate.wait(5):
                        raise RuntimeError("test gate timed out")
                super().start()

        def start_download():
            try:
                controller.download_model()
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        def close_controller():
            try:
                controller.close(wait=True)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        with mock.patch.object(
            suggestions_module.threading, "Thread", GatedThread
        ):
            starter = real_thread(target=start_download)
            starter.start()
            self.assertTrue(reached.wait(5))

            closer = real_thread(target=close_controller)
            closer.start()
            # Give close() time to reach the (potentially unstarted) thread.
            time.sleep(0.05)
            gate.set()

            starter.join(5)
            closer.join(5)

        self.assertFalse(starter.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(controller.closed)

    def test_close_wait_during_load_start_does_not_join_unstarted_thread(self):
        controller = self.make_controller(installed=True)
        real_thread = threading.Thread
        reached = threading.Event()
        gate = threading.Event()
        errors = []

        class GatedThread(real_thread):
            def start(self):
                if self.name == "fanart-sort-clip-load":
                    reached.set()
                    if not gate.wait(5):
                        raise RuntimeError("test gate timed out")
                super().start()

        def start_request():
            try:
                self.request(controller)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        def close_controller():
            try:
                controller.close(wait=True)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        with mock.patch.object(
            suggestions_module.threading, "Thread", GatedThread
        ):
            starter = real_thread(target=start_request)
            starter.start()
            self.assertTrue(reached.wait(5))

            closer = real_thread(target=close_controller)
            closer.start()
            time.sleep(0.05)
            gate.set()

            starter.join(5)
            closer.join(5)

        self.assertFalse(starter.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(controller.closed)
        self.assertTrue(self.embedders)
        self.assertTrue(self.embedders[0].closed)

    def test_is_busy_tracks_scans_until_they_complete_or_are_cancelled(self):
        controller = self.make_controller()
        self.request(controller)
        engine = self.wait_for_engine()

        self.assertTrue(controller.is_busy)
        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertFalse(controller.is_busy)

        self.request(controller)
        self.assertTrue(controller.is_busy)
        controller.cancel_scan()
        self.assertFalse(controller.is_busy)

    def test_one_shared_cache_is_reused_by_every_scan(self):
        cache = FakeCache()
        factory_calls = []

        def cache_factory():
            factory_calls.append(True)
            return cache

        controller = self.make_controller(cache_factory=cache_factory)
        self.request(controller)
        engine = self.wait_for_engine()

        self.assertIs(engine.cache, cache)
        self.assertEqual(factory_calls, [True])

        controller.cancel_scan()
        self.request(controller)
        self.assertIs(controller._engine, engine)
        self.assertEqual(factory_calls, [True])

    def test_cache_stats_prune_and_roots_delegate_to_the_cache(self):
        cache = FakeCache(root=self.root / "embeddings")
        store = FakeStore(installed=True)
        controller = self.make_controller(
            store=store, cache_factory=lambda: cache
        )

        self.assertIs(controller.cache_stats(), cache.stats_result)
        self.assertEqual(cache.stats_calls, ["clip-vit-b32"])
        self.assertEqual(controller.prune_cache(), 3)
        self.assertEqual(cache.prune_calls, ["clip-vit-b32"])
        self.assertEqual(controller.cache_root, cache.root)
        self.assertEqual(controller.model_root, store.root)

    def test_remove_blocked_folders_deletes_through_the_shared_cache(self):
        cache = FakeCache()
        controller = self.make_controller(cache_factory=lambda: cache)
        excluded = self.root / "dest" / "Private"
        included = excluded / "Allowed"

        self.assertEqual(
            controller.remove_blocked_folders(
                [excluded], included_folders=[included]
            ),
            1,
        )

        self.assertEqual(
            cache.remove_under_calls,
            [
                {
                    "model_id": "clip-vit-b32",
                    "folders": (excluded,),
                    "included_folders": (included,),
                    "cancel": None,
                }
            ],
        )
        self.assertEqual(controller.remove_blocked_folders([]), 0)
        self.assertEqual(len(cache.remove_under_calls), 1)

    def test_remove_blocked_folders_cancels_and_waits_for_the_scan(self):
        class WaitingEngine(FakeEngine):
            def __init__(self, embedder, cache, *, on_update=None):
                super().__init__(embedder, cache, on_update=on_update)
                self.waited = False

            def cancel(self, *, wait=False):
                self.cancel_count += 1
                self.waited = wait

        cache = FakeCache()
        controller = self.make_controller(
            cache_factory=lambda: cache,
            engine_factory=WaitingEngine,
        )
        self.request(controller)
        engine = self.wait_for_engine()
        self.updates.clear()
        seen_maintenance = []
        remove_under = cache.remove_under

        def checked_remove(*args, **kwargs):
            seen_maintenance.append(controller.is_maintaining)
            return remove_under(*args, **kwargs)

        cache.remove_under = checked_remove
        excluded = self.folders[0] / "Private"

        self.assertEqual(
            controller.remove_blocked_folders([excluded]), 1
        )

        self.assertTrue(engine.waited)
        self.assertEqual(seen_maintenance, [True])
        self.assertIsNone(controller._request)
        self.assertFalse(controller.is_maintaining)
        self.assertEqual(cache.remove_under_calls[0]["folders"], (excluded,))

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates, [])

    def test_remove_blocked_folders_tolerates_a_cache_without_the_api(self):
        controller = self.make_controller(
            cache_factory=lambda: SimpleNamespace()
        )

        self.assertEqual(
            controller.remove_blocked_folders(
                [self.root / "dest" / "Private"]
            ),
            0,
        )

    def test_clear_cache_cancels_the_scan_waits_and_does_not_restart_it(self):
        class WaitingEngine(FakeEngine):
            def __init__(self, embedder, cache, *, on_update=None):
                super().__init__(embedder, cache, on_update=on_update)
                self.waited = False

            def cancel(self, *, wait=False):
                self.cancel_count += 1
                self.waited = wait

        cache = FakeCache()
        controller = self.make_controller(
            cache_factory=lambda: cache,
            engine_factory=WaitingEngine,
        )
        self.request(controller)
        engine = self.wait_for_engine()
        embedder = self.embedders[0]
        self.updates.clear()

        controller.clear_cache()

        self.assertTrue(engine.waited)
        self.assertEqual(cache.clear_calls, ["clip-vit-b32"])
        self.assertEqual(len(engine.starts), 1)
        self.assertFalse(embedder.closed)

        engine.emit(
            make_snapshot(
                self.query,
                matches=[make_match(self.folders[0], 0.9)],
                embedded=1,
                total=1,
                complete=True,
            )
        )
        self.assertEqual(self.updates, [])

    def test_remove_model_closes_work_and_reports_model_missing(self):
        store = FakeStore(installed=True)
        controller = self.make_controller(store=store)
        self.request(controller)
        engine = self.wait_for_engine()
        embedder = self.embedders[0]

        removed = controller.remove_model()

        self.assertEqual(removed, REMOVE_MODEL_REMOVED)
        self.assertEqual(store.removed, 1)
        self.assertFalse(store.installed)
        self.assertEqual(engine.close_count, 1)
        self.assertTrue(embedder.closed)
        self.assertEqual(len(engine.starts), 1)
        self.assertEqual(self.updates[-1].phase, PHASE_MODEL_MISSING)

    def test_download_speed_is_smoothed_over_monotonic_samples(self):
        controller = self.make_controller()
        controller._download_event = threading.Event()
        self.updates.clear()

        def progress(downloaded):
            return SimpleNamespace(
                overall_downloaded=downloaded,
                overall_total=100,
            )

        with mock.patch.object(
            suggestions_module.time,
            "monotonic",
            side_effect=[10.0, 12.0, 14.0],
        ):
            controller._on_download_progress(progress(0))
            controller._on_download_progress(progress(20))
            controller._on_download_progress(progress(60))

        self.assertIsNone(self.updates[0].download_speed)
        self.assertEqual(self.updates[1].download_speed, 10.0)
        self.assertAlmostEqual(self.updates[2].download_speed, 13.0)
        self.assertEqual(self.updates[2].download_percent, 60.0)
        self.assertEqual(self.updates[2].download_fraction, 0.6)

    def test_new_download_resets_speed_tracking(self):
        store = BlockingStore()
        controller = self.make_controller(store=store)
        controller._download_speed = 99.0
        controller._download_sample_time = 1.0
        controller._download_sample_bytes = 5

        self.assertTrue(controller.download_model())
        self.assertIsNone(controller._download_speed)
        self.assertIsNone(controller._download_sample_time)
        self.assertIsNone(controller._download_sample_bytes)

        self.assertTrue(store.started.wait(5))
        controller.cancel_download()

    def test_loading_update_during_download_keeps_speed(self):
        store = BlockingStore()
        controller = self.make_controller(store=store)
        self.assertTrue(controller.download_model())
        self.assertTrue(store.started.wait(5))
        controller._download_speed = 123.0
        self.updates.clear()

        self.request(controller)

        update = self.updates[-1]
        self.assertEqual(update.phase, PHASE_LOADING_MODEL)
        self.assertEqual(update.download_speed, 123.0)
        self.assertEqual(update.download_total, controller._spec.size_bytes)
        controller.cancel_download()

    def test_model_load_after_a_download_has_no_stale_download_progress(self):
        # A finished download leaves its last byte counters behind.  A new
        # request that arrives while the model is loading must not reuse them:
        # the UI treats "loading + bytes" as an active download and hides the
        # Download row.
        controller = self.make_controller(installed=True)
        controller._embedder_loading = True
        controller._last_downloaded = 100
        controller._last_download_total = controller._spec.size_bytes
        controller._download_speed = 123.0
        self.updates.clear()

        self.request(controller)

        update = self.updates[-1]
        self.assertEqual(update.phase, PHASE_LOADING_MODEL)
        self.assertEqual(update.downloaded, 0)
        self.assertEqual(update.download_total, 0)
        self.assertIsNone(update.download_speed)
        self.assertIsNone(controller._download_thread)

    def test_cancel_worker_publishes_fresh_terminal_after_late_progress(self):
        store = FakeStore(installed=False)
        controller = self.make_controller(store=store)
        event = threading.Event()
        controller._download_event = event
        controller._download_thread = None

        controller.cancel_download()
        cancelled = controller.last_update
        # Simulate a progress callback that passed the cancellation check just
        # before cancel_download() emitted its update.
        controller._emit(
            SuggestionUpdate(
                phase=PHASE_LOADING_MODEL,
                downloaded=100,
                download_total=100,
            )
        )
        stale = controller.last_update

        with mock.patch.object(
            store,
            "ensure",
            side_effect=DownloadCancelled("cancelled"),
        ):
            controller._download_worker(event)

        final = controller.last_update
        self.assertEqual(final.phase, PHASE_MODEL_MISSING)
        self.assertGreater(final.sequence, cancelled.sequence)
        self.assertGreater(final.sequence, stale.sequence)
        self.assertFalse(final.is_busy)

    def test_successful_download_with_cleared_request_ends_terminal(self):
        store = FakeStore(installed=False)
        controller = self.make_controller(store=store)
        with mock.patch.object(controller, "_advance", lambda: None):
            self.request(controller)
        event = threading.Event()
        controller._download_event = event
        controller._download_thread = None

        with mock.patch.object(controller, "_advance", return_value=False):
            controller._download_worker(event)

        final = controller.last_update
        self.assertEqual(final.phase, PHASE_READY)
        self.assertTrue(final.complete)
        self.assertFalse(controller.is_busy)

    def test_successful_download_during_maintenance_ends_terminal(self):
        store = FakeStore(installed=False)
        controller = self.make_controller(store=store)
        with mock.patch.object(controller, "_advance", lambda: None):
            self.request(controller)
        event = threading.Event()
        controller._download_event = event
        controller._download_thread = None
        controller._maintenance = True

        controller._download_worker(event)
        controller._maintenance = False

        final = controller.last_update
        self.assertEqual(final.phase, PHASE_READY)
        self.assertTrue(final.complete)
        self.assertFalse(controller.is_busy)

    def test_download_percent_floors_and_caps_before_completion(self):
        def percent(downloaded, total):
            return SuggestionUpdate(
                phase=PHASE_LOADING_MODEL,
                downloaded=downloaded,
                download_total=total,
            ).download_percent

        self.assertEqual(percent(1, 3), 33.0)
        self.assertEqual(percent(995, 1000), 99.0)
        self.assertEqual(percent(999, 1000), 99.0)
        self.assertEqual(percent(1000, 1000), 100.0)

    def test_download_without_request_emits_terminal_non_busy_update(self):
        store = FakeStore(installed=False)
        controller = self.make_controller(store=store)
        self.assertEqual(controller._request, None)

        self.assertTrue(controller.download_model())

        wait_for(
            lambda: [
                update
                for update in self.updates
                if update.phase == PHASE_READY
                and not controller.is_busy
            ]
        )
        final = self.updates[-1]
        self.assertFalse(final.is_busy)
        self.assertIn("installed", final.message)
        self.assertTrue(store.installed)
        self.assertFalse(FakeEngine.instances)

    def test_request_scan_is_rejected_while_maintenance_is_active(self):
        controller = self.make_controller()
        controller._maintenance = True

        accepted = controller.request_scan(
            self.query, folders=self.folders, recursive=True
        )

        self.assertFalse(accepted)
        self.assertFalse(FakeEngine.instances)
        self.assertFalse(controller.is_busy)

        controller._maintenance = False
        self.assertTrue(
            controller.request_scan(
                self.query, folders=self.folders, recursive=True
            )
        )
        self.wait_for_engine()

    def test_remove_model_busy_and_absent_are_distinct_results(self):
        blocking = BlockingStore()
        controller = self.make_controller(store=blocking)
        self.assertTrue(controller.download_model())
        self.assertTrue(blocking.started.wait(5))

        self.assertEqual(controller.remove_model(), REMOVE_MODEL_BUSY)
        controller.cancel_download()
        wait_for(lambda: controller._download_thread is None)

        absent = FakeStore(installed=False)
        other = self.make_controller(store=absent)
        self.assertEqual(other.remove_model(), REMOVE_MODEL_NOT_INSTALLED)
        self.assertEqual(absent.removed, 0)

    def test_remove_model_failure_restores_state_and_reloads_model(self):
        store = FailingRemoveStore()
        controller = self.make_controller(store=store)
        self.request(controller)
        first_engine = self.wait_for_engine()
        first_embedder = self.embedders[0]
        self.assertEqual(self.updates[-1].phase, PHASE_SCANNING)

        with self.assertRaises(RuntimeError):
            controller.remove_model()

        self.assertEqual(store.remove_attempts, 1)
        self.assertTrue(first_embedder.closed)
        self.assertEqual(first_engine.close_count, 1)
        self.assertFalse(
            any(
                update.phase == PHASE_MODEL_MISSING
                for update in self.updates
            )
        )
        self.assertFalse(controller.is_maintaining)

        # The request is restored and the still-installed model is reloaded.
        wait_for(
            lambda: len(self.embedders) >= 2
            and len(FakeEngine.instances) >= 2
            and FakeEngine.instances[-1].starts
        )
        self.assertTrue(controller.model_installed)
        self.assertTrue(controller.is_busy)

    def test_concurrent_advance_starts_a_scan_only_once(self):
        controller = self.make_controller()
        with mock.patch.object(controller, "_advance", lambda: None):
            controller.request_scan(
                self.query, folders=self.folders, recursive=True
            )
        request = controller._request
        controller._embedder = FakeEmbedder()
        barrier = threading.Barrier(2)
        errors = []

        def start_scan():
            try:
                barrier.wait(5)
                controller._start_scan(request)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=start_scan) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)

        self.assertEqual(errors, [])
        self.assertEqual(
            sum(len(engine.starts) for engine in FakeEngine.instances), 1
        )

    def test_model_installed_and_verify_delegate_to_the_store(self):
        store = FakeStore(installed=True)
        store.verify_problems = ["onnx/model.onnx: SHA-256 mismatch"]
        controller = self.make_controller(store=store)

        self.assertTrue(controller.model_installed)
        self.assertEqual(
            controller.verify_model(),
            ["onnx/model.onnx: SHA-256 mismatch"],
        )

        store.installed = False
        self.assertFalse(controller.model_installed)

    def test_retry_after_download_failure_retries_the_download(self):
        store = FlakyStore(failures=1)
        controller = self.make_controller(store=store)
        self.request(controller)
        self.assertEqual(self.updates[-1].phase, PHASE_MODEL_MISSING)

        self.assertTrue(controller.download_model())
        wait_for(
            lambda: [
                update
                for update in self.updates
                if update.phase == PHASE_ERROR
            ]
        )
        self.assertIn("network down", self.updates[-1].message)
        self.assertFalse(FakeEngine.instances)

        controller.retry()
        engine = self.wait_for_engine()

        self.assertEqual(store.ensure_calls, 2)
        self.assertTrue(self.embedders[0].loaded)
        self.assertEqual(len(engine.starts), 1)
        self.assertEqual(engine.starts[0]["query"], self.query)

    def test_download_start_failure_is_reported_and_cleanup_does_not_join_it(self):
        controller = self.make_controller(store=FakeStore(installed=False))
        real_thread = threading.Thread

        class FailingThread(real_thread):
            def start(self):
                if self.name == "fanart-sort-clip-download":
                    raise RuntimeError("cannot start thread")
                super().start()

        with mock.patch.object(
            suggestions_module.threading, "Thread", FailingThread
        ):
            self.assertFalse(controller.download_model())

        self.assertEqual(self.updates[-1].phase, PHASE_ERROR)
        self.assertIn("cannot start thread", self.updates[-1].message)
        controller.close(wait=True)

    def test_load_start_failure_is_reported_and_retry_can_start_it(self):
        controller = self.make_controller(installed=True)
        real_thread = threading.Thread
        attempts = {"count": 0}

        class FailingOnceThread(real_thread):
            def start(self):
                if self.name == "fanart-sort-clip-load":
                    attempts["count"] += 1
                    if attempts["count"] == 1:
                        raise RuntimeError("cannot start thread")
                super().start()

        with mock.patch.object(
            suggestions_module.threading, "Thread", FailingOnceThread
        ):
            self.request(controller)

        self.assertEqual(self.updates[-1].phase, PHASE_ERROR)
        self.assertIn("cannot start thread", self.updates[-1].message)

        controller.retry()
        engine = self.wait_for_engine()
        self.assertEqual(len(engine.starts), 1)
        self.assertTrue(self.embedders[0].loaded)

    def test_load_failure_is_reported_as_error_and_retry_works(self):
        store = FakeStore(installed=True)
        attempts = {"count": 0}

        def embedder_factory(_model_dir, _spec):
            attempts["count"] += 1
            if attempts["count"] == 1:
                class BrokenEmbedder:
                    def load(self):
                        raise RuntimeError("bad onnx model")

                    def close(self):
                        pass

                return BrokenEmbedder()
            embedder = FakeEmbedder()
            self.embedders.append(embedder)
            return embedder

        controller = SuggestionController(
            self.updates.append,
            store=store,
            ready_check=lambda: True,
            embedder_factory=embedder_factory,
            engine_factory=FakeEngine,
            cache_factory=object,
        )
        self.controllers.append(controller)
        self.request(controller)

        wait_for(
            lambda: [
                update
                for update in self.updates
                if update.phase == PHASE_ERROR
            ]
        )
        self.assertIn("bad onnx model", self.updates[-1].message)

        controller.retry()
        engine = self.wait_for_engine()
        self.assertEqual(len(engine.starts), 1)
        self.assertTrue(self.embedders[0].loaded)


class SuggestionsImportTests(unittest.TestCase):
    def test_module_imports_without_heavy_dependencies(self):
        """The GTK app must be able to import the controller without ML."""

        script = r"""
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"numpy", "onnxruntime", "PIL"}:
            raise ImportError("blocked heavy import: " + fullname)
        return None

sys.meta_path.insert(0, Blocker())
import fanartsort.suggestions as suggestions
assert suggestions.PHASE_READY == "ready"
print("ok")
"""
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)

    def test_cache_root_works_without_numpy(self):
        """The cache folder action must not require the ML runtime."""

        script = r"""
import importlib.abc
import sys
from pathlib import Path

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"numpy", "onnxruntime", "PIL"}:
            raise ImportError("blocked heavy import: " + fullname)
        return None

sys.meta_path.insert(0, Blocker())
from fanartsort.embedding_cache import EmbeddingCache
from fanartsort.suggestions import SuggestionController

cache = EmbeddingCache(Path("/tmp/fanart-sort-no-numpy"))
assert cache.stats().entries == 0
controller = SuggestionController(ready_check=lambda: False)
assert controller.cache_root.name == "embeddings"
print("ok")
"""
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
