import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

from fanartsort.embedding_cache import EmbeddingCache
from fanartsort.scanning import (
    ScanEngine,
    _ScanJob,
    collect_folder_images,
    group_leaf_images,
    interleaved_paths,
)


class FakeEmbedder:
    def __init__(self, *, fail=()):
        self.spec = SimpleNamespace(id="fake-clip", embed_dim=2)
        self.fail = {Path(path) for path in fail}
        self.calls = []
        self.gate = None
        self.paused = None

    @staticmethod
    def _vector(path: Path):
        name = path.name.casefold()
        if name.startswith(("q", "a")):
            return [1.0, 0.0]
        if name.startswith("b"):
            return [0.0, 1.0]
        return [0.6, 0.8]

    def embed(self, image):
        path = Path(image)
        self.calls.append(("embed", [path]))
        if path in self.fail:
            raise ValueError("bad image")
        return np.array(self._vector(path), dtype=np.float32)

    def embed_many(self, images):
        paths = [Path(image) for image in images]
        self.calls.append(("embed_many", paths))
        if self.gate is not None:
            self.paused.set()
            self.gate.wait(5)
        output = []
        for path in paths:
            if path in self.fail:
                raise ValueError("bad image")
            output.append(self._vector(path))
        return np.array(output, dtype=np.float32)


@unittest.skipIf(np is None, "numpy required")
class ScanEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = EmbeddingCache(self.root / "cache")

    def make_image(self, relative: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake image")
        return path

    def cache_image(self, path: Path, vector=(1.0, 0.0)):
        self.cache.store(
            "fake-clip", path, np.array(vector, dtype=np.float32)
        )

    def no_prune_engine(self, embedder, updates=None, *, top_folders=10):
        return ScanEngine(
            embedder,
            self.cache,
            buffer_size=3,
            top_folders=top_folders,
            top_images=10,
            on_update=updates.append if updates is not None else None,
            prune_cache=False,
        )

    def engine(self, embedder, updates=None):
        return ScanEngine(
            embedder,
            self.cache,
            buffer_size=3,
            top_folders=3,
            top_images=10,
            on_update=updates.append if updates is not None else None,
        )

    def test_query_is_embedded_first_then_the_next_two(self):
        query = self.make_image("source/q1.jpg")
        next_two = [
            self.make_image("source/q2.jpg"),
            self.make_image("source/q3.jpg"),
        ]
        self.make_image("dest/A/a1.jpg")
        embedder = FakeEmbedder()
        engine = self.engine(embedder)

        engine.start(
            query,
            upcoming=next_two,
            folders=[self.root / "dest" / "A"],
        )
        engine.wait()

        self.assertEqual(embedder.calls[0], ("embed", [query]))
        self.assertEqual(embedder.calls[1], ("embed_many", next_two))

    def test_corpus_is_batched_in_threes_and_round_robin(self):
        query = self.make_image("source/q1.jpg")
        for name in ("a1.jpg", "a2.jpg", "a3.jpg"):
            self.make_image(f"dest/A/{name}")
        for name in ("b1.jpg", "b2.jpg"):
            self.make_image(f"dest/B/{name}")
        embedder = FakeEmbedder()
        engine = self.engine(embedder)

        engine.start(
            query,
            folders=[self.root / "dest" / "A", self.root / "dest" / "B"],
        )
        engine.wait()

        corpus_calls = [
            paths for kind, paths in embedder.calls if kind == "embed_many"
        ]
        self.assertEqual(
            corpus_calls[0],
            [
                self.root / "dest" / "A" / "a1.jpg",
                self.root / "dest" / "B" / "b1.jpg",
                self.root / "dest" / "A" / "a2.jpg",
            ],
        )
        self.assertTrue(all(len(paths) <= 3 for paths in corpus_calls))

    def test_cached_images_are_not_embedded_again(self):
        query = self.make_image("source/q1.jpg")
        a1 = self.make_image("dest/A/a1.jpg")
        self.make_image("dest/A/a2.jpg")
        self.cache.store("fake-clip", a1, np.array([1.0, 0.0]))
        embedder = FakeEmbedder()
        engine = self.engine(embedder)

        engine.start(query, folders=[self.root / "dest" / "A"])
        snapshot = engine.wait()

        embedded_paths = {
            path for _, paths in embedder.calls for path in paths
        }
        self.assertNotIn(a1, embedded_paths)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coverage.embedded, 2)
        self.assertEqual(snapshot.coverage.total, 2)

    def test_snapshots_progress_and_end_complete(self):
        query = self.make_image("source/q1.jpg")
        for name in ("a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg"):
            self.make_image(f"dest/A/{name}")
        self.make_image("dest/B/b1.jpg")
        updates = []
        engine = self.engine(FakeEmbedder(), updates)

        engine.start(
            query,
            folders=[self.root / "dest" / "A", self.root / "dest" / "B"],
        )
        final = engine.wait()

        self.assertGreaterEqual(len(updates), 3)
        self.assertFalse(updates[0].coverage.complete)
        self.assertTrue(final.coverage.complete)
        embedded = [snapshot.coverage.embedded for snapshot in updates]
        self.assertEqual(embedded, sorted(embedded))
        self.assertEqual(final.coverage.embedded, 5)
        self.assertEqual(final.coverage.total, 5)
        self.assertEqual(
            [match.folder.name for match in final.matches][0], "A"
        )

    def test_recursive_scanning_includes_nested_images(self):
        nested = self.make_image("dest/A/nested/a1.jpg")
        direct = self.make_image("dest/A/a2.jpg")
        images, errors = collect_folder_images(
            [self.root / "dest" / "A"], recursive=True
        )
        self.assertEqual(errors, [])
        self.assertEqual(
            set(images[self.root / "dest" / "A"]), {nested, direct}
        )

    def test_nested_destination_folders_are_grouped_as_leaves(self):
        query = self.make_image("source/q1.jpg")
        a1 = self.make_image("dest/A/a1.jpg")
        nested = self.make_image("dest/A/nested/a2.jpg")
        deep = self.make_image("dest/A/nested/deep/b1.jpg")
        b1 = self.make_image("dest/B/b1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest" / "A", self.root / "dest" / "B"],
        )
        final = engine.wait()

        self.assertTrue(final.coverage.complete)
        self.assertEqual(final.coverage.total, 4)
        self.assertEqual(final.coverage.embedded, 4)
        matches = {match.folder: match for match in final.matches}
        self.assertIn(a1.parent.resolve(), matches)
        self.assertIn(nested.parent.resolve(), matches)
        self.assertIn(deep.parent.resolve(), matches)
        self.assertIn(b1.parent.resolve(), matches)
        self.assertEqual(matches[a1.parent.resolve()].image_count, 1)
        self.assertEqual(matches[nested.parent.resolve()].image_count, 1)

    def test_overlapping_destination_folders_are_deduped(self):
        query = self.make_image("source/q1.jpg")
        a1 = self.make_image("dest/A/a1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest", self.root / "dest" / "A"],
        )
        final = engine.wait()

        self.assertEqual(final.coverage.total, 1)
        self.assertEqual(final.coverage.embedded, 1)
        self.assertEqual(len(final.matches), 1)
        self.assertEqual(final.matches[0].folder, a1.parent.resolve())
        self.assertEqual(final.matches[0].image_count, 1)

    def test_scan_skips_source_and_hidden_folders_in_destination(self):
        # The source lives inside the requested destination, so the walk
        # really does collect the source folder, its subtree, and a source
        # ancestor; they must all be rejected while a sibling leaf survives.
        query = self.make_image(
            "collection/dest/Series/Unsorted/q1.jpg"
        )
        source = query.parent
        source_sub = self.make_image(
            "collection/dest/Series/Unsorted/sub/inner.jpg"
        )
        source_ancestor = self.make_image(
            "collection/dest/Series/ancestor.jpg"
        )
        hidden = self.make_image(
            "collection/dest/Series/.hidden/x1.jpg"
        )
        valid = self.make_image("collection/dest/Series/Other/t1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "collection" / "dest" / "Series"],
            recursive=True,
        )
        final = engine.wait()

        folders = {match.folder for match in final.matches}
        self.assertEqual(folders, {valid.parent.resolve()})
        self.assertNotIn(source.resolve(), folders)
        self.assertNotIn(source_sub.parent.resolve(), folders)
        self.assertNotIn(source_ancestor.parent.resolve(), folders)
        self.assertNotIn(hidden.parent.resolve(), folders)
        self.assertEqual(final.coverage.total, 1)
        self.assertEqual(final.coverage.embedded, 1)

    def test_destination_root_image_is_not_a_candidate(self):
        query = self.make_image("source/q1.jpg")
        dest = self.root / "Pictures"
        # This image lives directly in the destination root.  Only its
        # subfolders are passed to the scanner, so it must not form a root
        # suggestion.
        self.make_image("Pictures/root.jpg")
        leaf = self.make_image("Pictures/Gachi/t1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(query, folders=[dest / "Gachi"], recursive=True)
        final = engine.wait()

        folders = {match.folder for match in final.matches}
        self.assertEqual(folders, {leaf.parent.resolve()})
        self.assertNotIn(dest.resolve(), folders)
        self.assertEqual(final.coverage.total, 1)

    def test_is_excluded_covers_source_tree_hidden_and_unrelated_folders(self):
        query = self.make_image("source/q1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())
        job = _ScanJob(engine, query, (), (), True)
        source = query.parent.resolve()

        self.assertTrue(job._is_excluded(source))
        self.assertTrue(job._is_excluded(source / "sub"))
        self.assertTrue(job._is_excluded(source.parent))
        self.assertTrue(job._is_excluded(self.root / ".hidden"))
        self.assertFalse(
            job._is_excluded(self.root / "unrelated" / "leaf")
        )

    def test_is_excluded_covers_blocked_folders_and_inclusion_overrides(self):
        query = self.make_image("source/q1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())
        blocked = self.root / "dest" / "Blocked"
        included = blocked / "Allowed"
        job = _ScanJob(
            engine,
            query,
            (),
            (),
            True,
            blocked_folders=[blocked],
            included_folders=[included],
        )

        self.assertTrue(job._is_excluded(blocked))
        self.assertTrue(job._is_excluded(blocked / "Other"))
        self.assertFalse(job._is_excluded(included))
        self.assertFalse(job._is_excluded(included / "nested"))

    def test_scan_skips_blocked_folder_subtrees(self):
        query = self.make_image("source/q1.jpg")
        good = self.make_image("dest/A/a1.jpg")
        self.make_image("dest/Blocked/x1.jpg")
        self.make_image("dest/Blocked/deep/x2.jpg")
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest"],
            blocked_folders=[self.root / "dest" / "Blocked"],
        )
        final = engine.wait()

        self.assertTrue(final.coverage.complete)
        self.assertEqual(
            {match.folder for match in final.matches},
            {good.parent.resolve()},
        )
        self.assertEqual(final.coverage.total, 1)
        self.assertEqual(final.coverage.embedded, 1)

    def test_inclusion_override_scans_only_the_override_subtree(self):
        query = self.make_image("source/q1.jpg")
        blocked = self.root / "dest" / "Blocked"
        good = self.make_image("dest/Blocked/Allowed/good.jpg")
        self.make_image("dest/Blocked/Other/other.jpg")
        self.make_image("dest/Blocked/direct.jpg")
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest"],
            blocked_folders=[blocked],
            included_folders=[blocked / "Allowed"],
        )
        final = engine.wait()

        self.assertTrue(final.coverage.complete)
        self.assertEqual(
            {match.folder for match in final.matches},
            {good.parent.resolve()},
        )
        self.assertEqual(final.coverage.total, 1)
        self.assertEqual(final.coverage.embedded, 1)

    def test_symlinked_image_outside_the_destination_tree_is_ignored(self):
        # group_leaf_images resolves image paths.  Without the requested-tree
        # filter a link's real parent outside the destination would become a
        # candidate (and the CLI, which uses ScanEngine directly, could rank
        # it).
        query = self.make_image("source/q1.jpg")
        inside = self.make_image("dest/A/a1.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        link = self.root / "dest" / "A" / "link.jpg"
        link.symlink_to(external)
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(query, folders=[self.root / "dest" / "A"])
        final = engine.wait()

        folders = {match.folder for match in final.matches}
        self.assertNotIn(external.parent.resolve(), folders)
        self.assertEqual(folders, {inside.parent.resolve()})
        self.assertEqual(final.coverage.total, 1)

    def test_hidden_destination_folders_are_skipped(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        hidden = self.make_image("dest/A/.hidden/x1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(query, folders=[self.root / "dest" / "A"])
        final = engine.wait()

        self.assertNotIn(
            hidden.parent.resolve(),
            {match.folder for match in final.matches},
        )
        self.assertEqual(final.coverage.total, 1)

    def test_leaf_scan_ignores_images_outside_the_destination_tree(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        self.make_image("dest/A/nested/a2.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = self.no_prune_engine(FakeEmbedder())

        engine.start(query, folders=[self.root / "dest" / "A"])
        final = engine.wait()

        folders = {match.folder for match in final.matches}
        self.assertEqual(
            folders,
            {
                (self.root / "dest" / "A").resolve(),
                (self.root / "dest" / "A" / "nested").resolve(),
            },
        )
        self.assertNotIn(external.parent.resolve(), folders)
        self.assertEqual(final.coverage.total, 2)

    def test_early_snapshot_includes_leaves_with_cached_vectors(self):
        query = self.make_image("source/q1.jpg")
        a1 = self.make_image("dest/A/a1.jpg")
        self.make_image("dest/A/a2.jpg")
        self.cache_image(a1)
        embedder = FakeEmbedder()
        embedder.gate = threading.Event()
        embedder.paused = threading.Event()
        updates = []
        engine = self.no_prune_engine(embedder, updates)

        engine.start(query, folders=[self.root / "dest" / "A"])
        self.assertTrue(embedder.paused.wait(5))

        early = [
            snapshot
            for snapshot in updates
            if not snapshot.coverage.complete
            and any(
                match.folder == a1.parent.resolve()
                for match in snapshot.matches
            )
        ]
        self.assertTrue(early)
        self.assertLess(early[-1].coverage.embedded, early[-1].coverage.total)

        embedder.gate.set()
        final = engine.wait()
        self.assertTrue(final.coverage.complete)
        self.assertEqual(final.coverage.total, 2)
        self.assertEqual(final.coverage.embedded, 2)

    def test_embedder_dimension_mismatch_is_not_counted_as_embedded(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")

        class WrongDimensionEmbedder(FakeEmbedder):
            def embed_many(self, images):
                paths = [Path(image) for image in images]
                self.calls.append(("embed_many", paths))
                return np.ones((len(paths), 3), dtype=np.float32)

        engine = self.engine(WrongDimensionEmbedder())
        engine.start(query, folders=[self.root / "dest" / "A"])
        snapshot = engine.wait()

        self.assertIsNotNone(snapshot)
        self.assertTrue(snapshot.coverage.complete)
        self.assertEqual(snapshot.coverage.total, 1)
        self.assertEqual(snapshot.coverage.embedded, 0)
        self.assertTrue(
            any(
                "invalid vector" in error
                for error in snapshot.coverage.errors
            )
        )

    def test_wait_on_an_unstarted_job_is_a_no_op(self):
        query = self.make_image("source/q1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())
        job = _ScanJob(engine, query, (), (), True)

        self.assertIsNone(job.wait(0.05))

    def test_cancelled_before_start_does_no_work(self):
        query = self.make_image("source/q1.jpg")
        embedder = FakeEmbedder()
        engine = self.no_prune_engine(embedder)
        job = _ScanJob(engine, query, (), (), True)
        job.cancel()

        job.start()
        snapshot = job.wait(5)

        self.assertEqual(embedder.calls, [])
        self.assertIsNotNone(snapshot)
        self.assertFalse(snapshot.coverage.complete)

    def test_close_cannot_join_a_job_before_its_thread_starts(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        engine = self.no_prune_engine(FakeEmbedder())
        started = threading.Event()
        release = threading.Event()
        original_start = _ScanJob.start

        def slow_start(job):
            started.set()
            release.wait(5)
            original_start(job)

        errors = []

        def run_start():
            try:
                engine.start(query, folders=[self.root / "dest" / "A"])
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        def run_close():
            try:
                engine.close()
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        with mock.patch.object(_ScanJob, "start", slow_start):
            starter = threading.Thread(target=run_start, daemon=True)
            starter.start()
            self.assertTrue(started.wait(5))
            closer = threading.Thread(target=run_close, daemon=True)
            closer.start()
            time.sleep(0.05)
            release.set()
            starter.join(5)
            closer.join(5)

        self.assertEqual(errors, [])
        self.assertFalse(engine.is_running)


    def test_cancel_stops_before_completion(self):
        query = self.make_image("source/q1.jpg")
        for index in range(30):
            self.make_image(f"dest/A/a{index:02d}.jpg")
        embedder = FakeEmbedder()
        embedder.gate = threading.Event()
        embedder.paused = threading.Event()
        engine = self.engine(embedder)

        engine.start(query, folders=[self.root / "dest" / "A"])
        self.assertTrue(embedder.paused.wait(5))
        engine.cancel()
        embedder.gate.set()
        snapshot = engine.wait()

        self.assertIsNotNone(snapshot)
        self.assertFalse(snapshot.coverage.complete)
        self.assertLess(snapshot.coverage.embedded, snapshot.coverage.total)

    def test_bad_image_is_recorded_and_others_continue(self):
        query = self.make_image("source/q1.jpg")
        good_one = self.make_image("dest/A/a1.jpg")
        bad = self.make_image("dest/A/bad.jpg")
        self.make_image("dest/A/a2.jpg")
        embedder = FakeEmbedder(fail={bad})
        engine = self.engine(embedder)

        engine.start(query, folders=[self.root / "dest" / "A"])
        snapshot = engine.wait()

        self.assertIsNotNone(snapshot)
        self.assertTrue(snapshot.coverage.complete)
        self.assertEqual(snapshot.coverage.embedded, 2)
        self.assertEqual(snapshot.coverage.total, 3)
        self.assertTrue(
            any(str(bad) in error for error in snapshot.coverage.errors)
        )
        self.assertFalse(
            any(str(good_one) in error for error in snapshot.coverage.errors)
        )

    def test_new_scan_cancels_the_old_one(self):
        first_query = self.make_image("source/q1.jpg")
        second_query = self.make_image("source/q2.jpg")
        for index in range(30):
            self.make_image(f"dest/A/a{index:02d}.jpg")
        embedder = FakeEmbedder()
        embedder.gate = threading.Event()
        embedder.paused = threading.Event()
        updates = []
        engine = self.engine(embedder, updates)

        engine.start(first_query, folders=[self.root / "dest" / "A"])
        self.assertTrue(embedder.paused.wait(5))
        embedder.gate.set()

        engine.start(second_query, folders=[self.root / "dest" / "A"])
        final = engine.wait()

        self.assertIsNotNone(final)
        self.assertEqual(final.query, second_query)
        self.assertTrue(final.coverage.complete)

    def test_query_failure_is_reported(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        embedder = FakeEmbedder(fail={query})
        engine = self.engine(embedder)

        engine.start(query, folders=[self.root / "dest" / "A"])
        snapshot = engine.wait()

        self.assertIsNotNone(snapshot)
        self.assertIsNotNone(snapshot.query_error)
        self.assertIn(str(query), snapshot.query_error)
        self.assertEqual(snapshot.matches, ())
        self.assertEqual(snapshot.coverage.embedded, 0)

    def test_collect_folder_images_honours_cancel(self):
        folder = self.root / "dest" / "A"
        folder.mkdir(parents=True)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            collect_folder_images([folder], cancel=cancel)

    def test_collect_folder_images_records_missing_folder(self):
        missing = self.root / "dest" / "missing"
        images, errors = collect_folder_images([missing], recursive=True)
        self.assertEqual(images[missing], [])
        self.assertEqual(len(errors), 1)
        self.assertIn(str(missing), errors[0])

    def test_collect_folder_images_prunes_blocked_subtrees(self):
        dest = self.root / "dest"
        blocked = dest / "Blocked"
        keep = self.make_image("dest/Keep/keep.jpg")
        self.make_image("dest/Blocked/other.jpg")
        self.make_image("dest/Blocked/deep/nested.jpg")

        images, errors = collect_folder_images(
            [dest], recursive=True, blocked_folders=[blocked]
        )

        found = [path for paths in images.values() for path in paths]
        self.assertEqual(errors, [])
        self.assertIn(keep, found)
        self.assertFalse(
            any(blocked in path.parents for path in found)
        )

    def test_collect_folder_images_keeps_included_subtrees(self):
        dest = self.root / "dest"
        blocked = dest / "Blocked"
        allowed = self.make_image("dest/Blocked/Allowed/good.jpg")
        self.make_image("dest/Blocked/Other/other.jpg")

        images, errors = collect_folder_images(
            [dest],
            recursive=True,
            blocked_folders=[blocked],
            included_folders=[blocked / "Allowed"],
        )

        found = [path for paths in images.values() for path in paths]
        self.assertEqual(errors, [])
        self.assertEqual(found, [allowed])

    def test_engine_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            ScanEngine(FakeEmbedder(), self.cache, top_folders=0)
        with self.assertRaises(ValueError):
            ScanEngine(FakeEmbedder(), self.cache, top_images=0)

    def test_completed_scan_prunes_stale_cache_entries(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        stale = self.make_image("dest/stale.jpg")
        self.cache.store("fake-clip", stale, np.array([1.0, 0.0]))
        stale_path = self.cache.path_for("fake-clip", stale)
        stale.unlink()

        engine = self.engine(FakeEmbedder())
        engine.start(query, folders=[self.root / "dest" / "A"])
        engine.wait()

        self.assertFalse(stale_path.exists())

    def test_close_from_callback_suppresses_later_updates(self):
        query = self.make_image("source/q1.jpg")
        for index in range(5):
            self.make_image(f"dest/A/a{index}.jpg")
        updates = []
        closed = threading.Event()
        engine = None

        def callback(snapshot):
            updates.append(snapshot)
            if not closed.is_set() and snapshot.coverage.total > 0:
                engine.close()
                closed.set()

        engine = ScanEngine(
            FakeEmbedder(),
            self.cache,
            on_update=callback,
            prune_cache=False,
        )
        engine.start(query, folders=[self.root / "dest" / "A"])
        self.assertTrue(closed.wait(5))
        engine.wait(5)
        count = len(updates)
        time.sleep(0.05)
        self.assertEqual(len(updates), count)

    def test_cancel_wait_from_callback_does_not_deadlock(self):
        query = self.make_image("source/q1.jpg")
        for index in range(5):
            self.make_image(f"dest/A/a{index}.jpg")
        cancelled = threading.Event()
        engine = None

        def callback(snapshot):
            if not cancelled.is_set() and snapshot.coverage.total > 0:
                engine.cancel(wait=True)
                cancelled.set()

        engine = ScanEngine(
            FakeEmbedder(),
            self.cache,
            on_update=callback,
            prune_cache=False,
        )
        engine.start(query, folders=[self.root / "dest" / "A"])
        self.assertTrue(cancelled.wait(5))
        snapshot = engine.wait(5)
        self.assertIsNotNone(snapshot)
        self.assertFalse(snapshot.coverage.complete)

    def test_new_start_reopens_a_closed_engine(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        updates = []
        engine = self.engine(FakeEmbedder(), updates)
        engine.close()
        engine.start(query, folders=[self.root / "dest" / "A"])
        snapshot = engine.wait()
        self.assertIsNotNone(snapshot)
        self.assertTrue(updates)


class OrderingTests(unittest.TestCase):
    def test_interleaved_paths_round_robin(self):
        one = Path("/A/1.jpg")
        two = Path("/A/2.jpg")
        three = Path("/B/1.jpg")
        order = interleaved_paths(
            {
                Path("/A"): [one, two],
                Path("/B"): [three],
            }
        )
        self.assertEqual(order, [one, three, two])

    def test_group_leaf_images_regroups_and_dedupes(self):
        first = Path("/dest/A/one.jpg")
        nested = Path("/dest/A/nested/two.jpg")
        duplicate = Path("/dest/A/one.jpg")
        grouped = group_leaf_images(
            {
                Path("/dest"): [first, nested],
                Path("/dest/A"): [duplicate],
            }
        )
        self.assertEqual(
            grouped[Path("/dest/A").resolve()], [first.resolve()]
        )
        self.assertEqual(
            grouped[Path("/dest/A/nested").resolve()], [nested.resolve()]
        )


if __name__ == "__main__":
    unittest.main()
