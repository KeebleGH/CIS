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

    def leaf_engine(self, embedder, updates=None, *, top_folders=10):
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

    def test_include_cached_regroups_nested_destinations_as_leaves(self):
        query = self.make_image("source/q1.jpg")
        a1 = self.make_image("dest/A/a1.jpg")
        nested = self.make_image("dest/A/nested/a2.jpg")
        deep = self.make_image("dest/A/nested/deep/b1.jpg")
        b1 = self.make_image("dest/B/b1.jpg")
        engine = self.leaf_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest" / "A", self.root / "dest" / "B"],
            include_cached=True,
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

    def test_include_cached_adds_external_cache_leaves_without_embedding(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external, (0.0, 1.0))
        embedder = FakeEmbedder()
        engine = self.leaf_engine(embedder)

        engine.start(
            query,
            folders=[self.root / "dest" / "A"],
            include_cached=True,
        )
        final = engine.wait()

        folders = {match.folder for match in final.matches}
        self.assertIn(external.parent.resolve(), folders)
        self.assertEqual(final.coverage.total, 2)
        self.assertEqual(final.coverage.embedded, 2)
        embedded = {
            path for _kind, paths in embedder.calls for path in paths
        }
        self.assertNotIn(external.resolve(), embedded)

    def test_include_cached_dedupes_overlapping_folders_and_cache(self):
        query = self.make_image("source/q1.jpg")
        a1 = self.make_image("dest/A/a1.jpg")
        self.cache_image(a1)
        engine = self.leaf_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest", self.root / "dest" / "A"],
            include_cached=True,
        )
        final = engine.wait()

        self.assertEqual(final.coverage.total, 1)
        self.assertEqual(final.coverage.embedded, 1)
        self.assertEqual(len(final.matches), 1)
        self.assertEqual(final.matches[0].folder, a1.parent.resolve())
        self.assertEqual(final.matches[0].image_count, 1)

    def test_include_cached_excludes_source_ancestors_and_destination_root(self):
        query = self.make_image("source/q1.jpg")
        source_sub = self.make_image("source/sub/inner.jpg")
        ancestor = self.make_image("ancestor.jpg")
        dest = self.root / "Pictures"
        dest_image = self.make_image("Pictures/root.jpg")
        leaf = self.make_image("Pictures/Gachi/Tamsy/t1.jpg")
        for path in (source_sub, ancestor, dest_image, leaf):
            self.cache_image(path)
        engine = self.leaf_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[dest],
            recursive=True,
            include_cached=True,
            exclude_folders=[dest],
        )
        final = engine.wait()

        folders = {match.folder for match in final.matches}
        self.assertEqual(folders, {leaf.parent.resolve()})
        self.assertNotIn(source_sub.parent.resolve(), folders)
        self.assertNotIn(self.root.resolve(), folders)
        self.assertNotIn(dest.resolve(), folders)
        self.assertEqual(final.coverage.total, 1)
        self.assertEqual(final.coverage.embedded, 1)

    def test_include_cached_skips_hidden_cache_folders(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        hidden = self.make_image("elsewhere/.hidden/x1.jpg")
        engine = self.leaf_engine(FakeEmbedder())

        with mock.patch.object(
            self.cache,
            "cached_folders",
            return_value={
                hidden.parent.resolve(): {
                    hidden.resolve(): np.array([1.0, 0.0], dtype=np.float32)
                }
            },
        ):
            engine.start(
                query,
                folders=[self.root / "dest" / "A"],
                include_cached=True,
            )
            final = engine.wait()

        self.assertNotIn(
            hidden.parent.resolve(),
            {match.folder for match in final.matches},
        )
        self.assertEqual(final.coverage.total, 1)

    def test_include_cached_false_keeps_recursive_top_level_behaviour(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        self.make_image("dest/A/nested/a2.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = self.leaf_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest" / "A"],
            include_cached=False,
        )
        final = engine.wait()

        self.assertEqual(len(final.matches), 1)
        self.assertEqual(
            final.matches[0].folder, self.root / "dest" / "A"
        )
        self.assertEqual(final.matches[0].image_count, 2)
        self.assertEqual(final.coverage.total, 2)
        self.assertNotIn(
            external.parent.resolve(),
            {match.folder for match in final.matches},
        )

    def test_include_cached_early_snapshot_has_cached_leaves(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        self.make_image("dest/A/a2.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external, (0.0, 1.0))
        embedder = FakeEmbedder()
        embedder.gate = threading.Event()
        embedder.paused = threading.Event()
        updates = []
        engine = self.leaf_engine(embedder, updates)

        engine.start(
            query,
            folders=[self.root / "dest" / "A"],
            include_cached=True,
        )
        self.assertTrue(embedder.paused.wait(5))

        early = [
            snapshot
            for snapshot in updates
            if not snapshot.coverage.complete
            and any(
                match.folder == external.parent.resolve()
                for match in snapshot.matches
            )
        ]
        self.assertTrue(early)
        self.assertLess(early[-1].coverage.embedded, early[-1].coverage.total)

        embedder.gate.set()
        final = engine.wait()
        self.assertTrue(final.coverage.complete)
        self.assertEqual(final.coverage.total, 3)
        self.assertEqual(final.coverage.embedded, 3)

    def test_include_cached_scan_can_be_cancelled(self):
        query = self.make_image("source/q1.jpg")
        for index in range(30):
            self.make_image(f"dest/A/a{index:02d}.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        embedder = FakeEmbedder()
        embedder.gate = threading.Event()
        embedder.paused = threading.Event()
        engine = self.leaf_engine(embedder)

        engine.start(
            query,
            folders=[self.root / "dest" / "A"],
            include_cached=True,
        )
        self.assertTrue(embedder.paused.wait(5))
        engine.cancel()
        embedder.gate.set()
        snapshot = engine.wait()

        self.assertIsNotNone(snapshot)
        self.assertFalse(snapshot.coverage.complete)
        self.assertLess(
            snapshot.coverage.embedded, snapshot.coverage.total
        )

    def test_include_cached_skips_stale_cache_folders(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        stale = self.make_image("elsewhere/Stale/s1.jpg")
        self.cache_image(stale)
        stale.unlink()
        engine = self.leaf_engine(FakeEmbedder())

        engine.start(
            query,
            folders=[self.root / "dest" / "A"],
            include_cached=True,
        )
        final = engine.wait()

        self.assertNotIn(
            stale.parent.resolve(),
            {match.folder for match in final.matches},
        )
        self.assertEqual(final.coverage.total, 1)

    def test_cache_corpus_memo_is_reused_until_invalidated(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = self.leaf_engine(FakeEmbedder())

        with mock.patch.object(
            self.cache,
            "cached_folders",
            wraps=self.cache.cached_folders,
        ) as loader:
            engine.start(
                query,
                folders=[self.root / "dest" / "A"],
                include_cached=True,
            )
            engine.wait()
            engine.start(
                query,
                folders=[self.root / "dest" / "A"],
                include_cached=True,
            )
            engine.wait()
            self.assertEqual(loader.call_count, 1)

            corpus = engine.cache_corpus()
            self.assertIn(external.parent.resolve(), corpus)

            engine.invalidate_cache_corpus()
            engine.start(
                query,
                folders=[self.root / "dest" / "A"],
                include_cached=True,
            )
            engine.wait()
            self.assertEqual(loader.call_count, 2)

    def test_relocation_updates_the_memo_incrementally(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        old = self.make_image("elsewhere/Old/x1.jpg")
        self.cache_image(old)
        engine = self.leaf_engine(FakeEmbedder())
        engine.start(
            query,
            folders=[self.root / "dest" / "A"],
            include_cached=True,
        )
        engine.wait()

        new = self.root / "elsewhere" / "New" / "x1.jpg"
        new.parent.mkdir(parents=True)
        new.write_bytes(old.read_bytes())
        old.unlink()
        vector = self.cache.relocate("fake-clip", old, new)
        self.assertIsNotNone(vector)
        engine.note_relocated_image(old, new, vector)

        corpus = engine.cache_corpus()
        self.assertNotIn(old.resolve(), corpus.get(old.parent.resolve(), {}))
        self.assertIn(new.resolve(), corpus[new.parent.resolve()])

    def test_relocated_memo_vector_is_normalized_and_validated(self):
        old = self.make_image("elsewhere/Old/x1.jpg")
        self.cache_image(old)
        engine = self.leaf_engine(FakeEmbedder())
        engine.cache_corpus()

        new = self.make_image("elsewhere/New/x1.jpg")
        other = self.make_image("elsewhere/New/x2.jpg")
        engine.note_relocated_image(old, new, np.array([3.0, 4.0]))

        vector = engine.cache_corpus()[new.parent.resolve()][new.resolve()]
        np.testing.assert_allclose(vector, [0.6, 0.8], atol=1e-6)

        # A zero or wrongly sized vector must not be inserted.
        engine.note_relocated_image(old, other, np.zeros(2))
        engine.note_relocated_image(old, other, np.ones(3))
        corpus = engine.cache_corpus()
        self.assertNotIn(other.resolve(), corpus.get(other.parent.resolve(), {}))

    def test_cache_corpus_preparation_normalizes_and_filters_vectors(self):
        folder = self.make_image("elsewhere/Leaf/x1.jpg").parent
        path = folder / "x1.jpg"
        zero = folder / "zero.jpg"
        wrong = folder / "wrong.jpg"
        engine = self.leaf_engine(FakeEmbedder())

        prepared = engine._prepare_corpus(
            {
                folder: {
                    path: np.array([3.0, 4.0], dtype=np.float32),
                    zero: np.zeros(2, dtype=np.float32),
                    wrong: np.ones(3, dtype=np.float32),
                }
            }
        )

        np.testing.assert_allclose(
            prepared[folder.resolve()][path.resolve()],
            [0.6, 0.8],
            atol=1e-6,
        )
        self.assertNotIn(zero.resolve(), prepared[folder.resolve()])
        self.assertNotIn(wrong.resolve(), prepared[folder.resolve()])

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

    def test_cache_corpus_failure_keeps_destination_suggestions(self):
        query = self.make_image("source/q1.jpg")
        a1 = self.make_image("dest/A/a1.jpg")
        engine = self.leaf_engine(FakeEmbedder())

        with mock.patch.object(
            self.cache,
            "cached_folders",
            side_effect=OSError("cache unavailable"),
        ):
            engine.start(
                query,
                folders=[self.root / "dest" / "A"],
                include_cached=True,
            )
            final = engine.wait()

        self.assertIsNotNone(final)
        self.assertTrue(final.coverage.complete)
        self.assertEqual(final.coverage.total, 1)
        self.assertEqual(final.coverage.embedded, 1)
        self.assertEqual(final.matches[0].folder, a1.parent.resolve())
        self.assertTrue(
            any(
                "cache corpus" in error
                for error in final.coverage.errors
            )
        )

    def test_cache_corpus_is_loaded_once_for_concurrent_callers(self):
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = self.leaf_engine(FakeEmbedder())
        started = threading.Event()
        release = threading.Event()
        calls = []
        original = self.cache.cached_folders

        def blocking_loader(model_id, cancel=None):
            calls.append(model_id)
            started.set()
            release.wait(5)
            return original(model_id)

        results = []
        errors = []

        def load():
            try:
                results.append(engine.cache_corpus())
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        with mock.patch.object(
            self.cache, "cached_folders", side_effect=blocking_loader
        ):
            threads = [
                threading.Thread(target=load, daemon=True) for _ in range(2)
            ]
            for thread in threads:
                thread.start()
            self.assertTrue(started.wait(5))
            time.sleep(0.05)
            release.set()
            for thread in threads:
                thread.join(5)

        self.assertEqual(errors, [])
        self.assertEqual(calls, ["fake-clip"])
        self.assertEqual(len(results), 2)
        self.assertIn(external.parent.resolve(), results[0])

    def test_cache_corpus_invalidated_during_load_is_reloaded(self):
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = self.leaf_engine(FakeEmbedder())
        started = threading.Event()
        release = threading.Event()
        calls = []
        original = self.cache.cached_folders

        def loader(model_id, cancel=None):
            calls.append(model_id)
            if len(calls) == 1:
                started.set()
                release.wait(5)
                return {}
            return original(model_id)

        results = []
        errors = []

        def load():
            try:
                results.append(engine.cache_corpus())
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        with mock.patch.object(
            self.cache, "cached_folders", side_effect=loader
        ):
            thread = threading.Thread(target=load, daemon=True)
            thread.start()
            self.assertTrue(started.wait(5))
            engine.invalidate_cache_corpus()
            release.set()
            thread.join(5)

        self.assertEqual(errors, [])
        self.assertEqual(len(calls), 2)
        self.assertIn(external.parent.resolve(), results[0])

    def test_scan_prune_that_removes_entries_invalidates_the_memo(self):
        query = self.make_image("source/q1.jpg")
        self.make_image("dest/A/a1.jpg")
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = ScanEngine(
            FakeEmbedder(),
            self.cache,
            prune_cache=True,
            on_update=None,
        )

        engine.cache_corpus()
        with mock.patch.object(
            self.cache, "prune", return_value=0
        ):
            engine.start(
                query,
                folders=[self.root / "dest" / "A"],
                include_cached=True,
            )
            engine.wait()
        self.assertIsNotNone(engine._cache_corpus)

        with mock.patch.object(
            self.cache, "prune", return_value=1
        ):
            engine.start(
                query,
                folders=[self.root / "dest" / "A"],
                include_cached=True,
            )
            engine.wait()
        self.assertIsNone(engine._cache_corpus)

    def test_close_forgets_the_cache_corpus_memo(self):
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = self.leaf_engine(FakeEmbedder())
        engine.cache_corpus()
        self.assertIsNotNone(engine._cache_corpus)

        engine.close()

        self.assertIsNone(engine._cache_corpus)

    def test_wait_on_an_unstarted_job_is_a_no_op(self):
        query = self.make_image("source/q1.jpg")
        engine = self.leaf_engine(FakeEmbedder())
        job = _ScanJob(engine, query, (), (), True)

        self.assertIsNone(job.wait(0.05))

    def test_cancelled_before_start_does_no_work(self):
        query = self.make_image("source/q1.jpg")
        embedder = FakeEmbedder()
        engine = self.leaf_engine(embedder)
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
        engine = self.leaf_engine(FakeEmbedder())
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

    def test_cache_corpus_honours_cancellation(self):
        external = self.make_image("elsewhere/Leaf/x1.jpg")
        self.cache_image(external)
        engine = self.leaf_engine(FakeEmbedder())
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            engine.cache_corpus(cancel=cancel)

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
