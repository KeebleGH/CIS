import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

from cis.embedding_cache import (
    CacheStats,
    EmbeddingCache,
    default_cache_root,
)


@unittest.skipIf(np is None, "numpy required")
class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "cache"
        self.cache = EmbeddingCache(self.root)
        self.image = Path(self.temp.name) / "image.jpg"
        self.image.write_bytes(b"image-bytes")

    def test_store_and_load_returns_unit_vector(self):
        self.cache.store("clip-vit-b32", self.image, np.array([3.0, 4.0]))
        vector = self.cache.load(
            "clip-vit-b32", self.image, expected_dim=2
        )
        self.assertIsNotNone(vector)
        np.testing.assert_allclose(vector, [0.6, 0.8], atol=1e-6)

    def test_size_change_invalidates_entry_and_is_overwritten_in_place(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self.image.write_bytes(b"a different, longer payload")
        self.assertIsNone(self.cache.load("clip-vit-b32", self.image))

        self.cache.store("clip-vit-b32", self.image, np.array([0.0, 1.0]))
        self.assertEqual(
            len(list((self.root / "clip-vit-b32").glob("*.npy"))), 1
        )
        self.assertEqual(
            len(list((self.root / "clip-vit-b32").glob("*.json"))), 1
        )

    def test_mtime_change_invalidates_entry(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        stat = self.image.stat()
        os.utime(
            self.image,
            ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000),
        )
        self.assertIsNone(self.cache.load("clip-vit-b32", self.image))

    def test_models_are_isolated(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self.assertIsNone(self.cache.load("other-model", self.image))

    def test_expected_dimension_mismatch_is_a_miss(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self.assertIsNone(
            self.cache.load("clip-vit-b32", self.image, expected_dim=3)
        )

    def test_zero_vector_is_rejected(self):
        with self.assertRaises(ValueError):
            self.cache.store("clip-vit-b32", self.image, np.array([0.0, 0.0]))

    def test_non_finite_vector_is_rejected(self):
        with self.assertRaises(ValueError):
            self.cache.store(
                "clip-vit-b32", self.image, np.array([np.nan, 1.0])
            )

    def test_corrupt_cache_file_is_a_miss(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        path = self.cache.path_for("clip-vit-b32", self.image)
        path.write_bytes(b"not a numpy file")
        self.assertIsNone(self.cache.load("clip-vit-b32", self.image))

    def _rewrite_sidecar(self, image_path, **changes):
        sidecar = self.cache.path_for(
            "clip-vit-b32", image_path
        ).with_suffix(".json")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        metadata.update(changes)
        sidecar.write_text(json.dumps(metadata), encoding="utf-8")
        return sidecar

    def test_unusable_recorded_path_is_a_miss_not_a_crash(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self._rewrite_sidecar(self.image, path="/tmp/unusable\0image.jpg")

        self.assertIsNone(
            self.cache.load(
                "clip-vit-b32", Path("/tmp/unusable\0image.jpg")
            )
        )
        self.assertEqual(self.cache.prune("clip-vit-b32"), 1)

    def test_prune_removes_noncanonical_path_aliases(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        alias = str(
            self.image.parent
            / ".."
            / self.image.parent.name
            / self.image.name
        )
        self._rewrite_sidecar(self.image, path=alias)

        self.assertEqual(self.cache.prune("clip-vit-b32"), 1)

    def test_prune_removes_sidecars_that_do_not_match_their_key(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        other = Path(self.temp.name) / "other.jpg"
        other.write_bytes(b"other")
        self._rewrite_sidecar(self.image, path=str(other.resolve()))

        self.assertEqual(self.cache.prune("clip-vit-b32"), 1)

    def test_deeply_nested_sidecar_json_is_skipped_and_pruned(self):
        model_dir = self.root / "clip-vit-b32"
        model_dir.mkdir(parents=True)
        bad = model_dir / "bad.json"
        bad.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")

        self.assertEqual(self.cache.prune("clip-vit-b32"), 1)
        self.assertFalse(bad.exists())

    def test_sidecar_dimension_mismatch_is_a_miss(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self._rewrite_sidecar(self.image, dim=3)

        self.assertIsNone(self.cache.load("clip-vit-b32", self.image))

    def test_relocate_source_equals_destination_keeps_the_entry(self):
        self.cache.store("clip-vit-b32", self.image, np.array([3.0, 4.0]))

        vector = self.cache.relocate(
            "clip-vit-b32", self.image, self.image
        )

        self.assertIsNotNone(vector)
        np.testing.assert_allclose(vector, [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(
            self.cache.load("clip-vit-b32", self.image),
            [0.6, 0.8],
            atol=1e-6,
        )
        self.assertEqual(
            len(list((self.root / "clip-vit-b32").glob("*.npy"))), 1
        )

    def test_relocate_rejects_zero_and_non_finite_vectors(self):
        destination = Path(self.temp.name) / "destination.jpg"
        destination.write_bytes(b"destination")
        vector_path = self.cache.path_for("clip-vit-b32", self.image)

        for bad in (np.zeros(2), np.array([np.nan, 1.0])):
            vector_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(vector_path, bad)
            metadata = {
                "path": str(self.image.resolve()),
                "size": self.image.stat().st_size,
                "mtime_ns": self.image.stat().st_mtime_ns,
                "dim": int(bad.size),
            }
            vector_path.with_suffix(".json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            self.assertIsNone(
                self.cache.relocate(
                    "clip-vit-b32", self.image, destination
                )
            )
            self.assertFalse(
                self.cache.path_for("clip-vit-b32", destination).exists()
            )

    def test_relocate_with_another_model_does_not_touch_the_entry(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        destination = Path(self.temp.name) / "destination.jpg"
        destination.write_bytes(b"destination")

        self.assertIsNone(
            self.cache.relocate(
                "other-model", self.image, destination
            )
        )
        self.assertIsNotNone(
            self.cache.load("clip-vit-b32", self.image)
        )

    def test_relocate_moves_an_entry_after_the_old_file_is_gone(self):
        self.cache.store("clip-vit-b32", self.image, np.array([3.0, 4.0]))
        old_vector = self.cache.path_for("clip-vit-b32", self.image)
        old_sidecar = old_vector.with_suffix(".json")
        destination = Path(self.temp.name) / "moved.jpg"
        destination.write_bytes(self.image.read_bytes())
        self.image.unlink()

        vector = self.cache.relocate(
            "clip-vit-b32", self.image, destination
        )

        self.assertIsNotNone(vector)
        np.testing.assert_allclose(vector, [0.6, 0.8], atol=1e-6)
        moved = self.cache.load("clip-vit-b32", destination)
        self.assertIsNotNone(moved)
        np.testing.assert_allclose(moved, [0.6, 0.8], atol=1e-6)
        self.assertIsNone(self.cache.load("clip-vit-b32", self.image))
        self.assertFalse(old_vector.exists())
        self.assertFalse(old_sidecar.exists())
        self.assertEqual(
            len(list((self.root / "clip-vit-b32").glob("*.npy"))), 1
        )

    def test_relocate_without_a_usable_entry_returns_none(self):
        destination = Path(self.temp.name) / "destination.jpg"
        destination.write_bytes(b"destination")
        self.assertIsNone(
            self.cache.relocate(
                "clip-vit-b32", self.image, destination
            )
        )

    def test_relocate_keeps_the_old_entry_when_destination_is_missing(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        missing = Path(self.temp.name) / "missing-destination.jpg"

        self.assertIsNone(
            self.cache.relocate("clip-vit-b32", self.image, missing)
        )

        self.assertIsNotNone(self.cache.load("clip-vit-b32", self.image))

    def test_no_temporary_files_left_behind(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        leftovers = [
            path
            for path in self.root.rglob("*")
            if path.is_file() and path.name.endswith(".tmp")
        ]
        self.assertEqual(leftovers, [])

    def test_prune_removes_entries_for_deleted_images(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self.image.unlink()
        self.assertEqual(self.cache.prune("clip-vit-b32"), 1)
        self.assertEqual(
            list((self.root / "clip-vit-b32").glob("*")), []
        )

    def test_prune_removes_entries_when_the_source_size_changes(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self.image.write_bytes(b"a different, longer payload")

        self.assertEqual(self.cache.prune("clip-vit-b32"), 1)
        self.assertFalse(
            self.cache.path_for("clip-vit-b32", self.image).exists()
        )

    def test_prune_keeps_current_entries(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self.assertEqual(self.cache.prune("clip-vit-b32"), 0)
        self.assertIsNotNone(self.cache.load("clip-vit-b32", self.image))

    def test_prune_removes_old_layout_without_sidecar(self):
        model_dir = self.root / "clip-vit-b32"
        model_dir.mkdir(parents=True)
        (model_dir / "old.npy").write_bytes(b"old")
        self.assertEqual(self.cache.prune("clip-vit-b32"), 1)
        self.assertFalse((model_dir / "old.npy").exists())

    def test_prune_preserves_entries_when_source_stat_fails(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        target = self.image.resolve()
        real_stat = Path.stat

        def flaky_stat(path, *args, **kwargs):
            if path == target:
                raise PermissionError(13, "temporarily unavailable")
            return real_stat(path, *args, **kwargs)

        with mock.patch.object(Path, "stat", flaky_stat):
            self.assertEqual(self.cache.prune("clip-vit-b32"), 0)

        self.assertIsNotNone(self.cache.load("clip-vit-b32", self.image))

    def test_prune_removes_leftover_temporary_files(self):
        model_dir = self.root / "clip-vit-b32"
        model_dir.mkdir(parents=True)
        (model_dir / "leftover.tmp").write_bytes(b"tmp")
        (model_dir / ".hidden.tmp").write_bytes(b"tmp")
        self.assertEqual(self.cache.prune("clip-vit-b32"), 2)
        self.assertEqual(
            [path for path in model_dir.iterdir() if path.name.endswith(".tmp")],
            [],
        )

    def test_prune_tolerates_directories_named_like_cache_files(self):
        model_dir = self.root / "clip-vit-b32"
        model_dir.mkdir(parents=True)
        (model_dir / "bad.json").mkdir()
        (model_dir / "bad.npy").mkdir()

        self.assertEqual(self.cache.prune("clip-vit-b32"), 0)
        self.assertTrue((model_dir / "bad.json").is_dir())
        self.assertTrue((model_dir / "bad.npy").is_dir())

    def test_remove_under_deletes_only_entries_inside_the_folders(self):
        excluded = Path(self.temp.name) / "photos"
        excluded.mkdir()
        blocked = excluded / "trip.jpg"
        blocked.write_bytes(b"blocked")
        kept = Path(self.temp.name) / "art" / "drawing.jpg"
        kept.parent.mkdir()
        kept.write_bytes(b"kept")
        self.cache.store("clip-vit-b32", blocked, np.array([1.0, 0.0]))
        self.cache.store("clip-vit-b32", kept, np.array([0.0, 1.0]))
        blocked_vector = self.cache.path_for("clip-vit-b32", blocked)

        self.assertEqual(
            self.cache.remove_under("clip-vit-b32", [excluded]), 1
        )

        self.assertFalse(blocked_vector.exists())
        self.assertFalse(blocked_vector.with_suffix(".json").exists())
        self.assertIsNone(self.cache.load("clip-vit-b32", blocked))
        self.assertIsNotNone(self.cache.load("clip-vit-b32", kept))

    def test_remove_under_keeps_included_override_subtrees(self):
        excluded = Path(self.temp.name) / "photos"
        included = excluded / "good"
        included.mkdir(parents=True)
        kept = included / "favourite.jpg"
        kept.write_bytes(b"kept")
        blocked = excluded / "other.jpg"
        blocked.write_bytes(b"blocked")
        self.cache.store("clip-vit-b32", kept, np.array([1.0, 0.0]))
        self.cache.store("clip-vit-b32", blocked, np.array([0.0, 1.0]))

        removed = self.cache.remove_under(
            "clip-vit-b32",
            [excluded],
            included_folders=[included],
        )

        self.assertEqual(removed, 1)
        self.assertIsNotNone(self.cache.load("clip-vit-b32", kept))
        self.assertIsNone(self.cache.load("clip-vit-b32", blocked))

    def test_remove_under_deletes_broken_sidecars_with_vectors(self):
        excluded = Path(self.temp.name) / "photos"
        excluded.mkdir()
        blocked = excluded / "trip.jpg"
        blocked.write_bytes(b"blocked")
        self.cache.store("clip-vit-b32", blocked, np.array([1.0, 0.0]))
        model_dir = self.root / "clip-vit-b32"
        broken = model_dir / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        broken_vector = model_dir / "broken.npy"
        broken_vector.write_bytes(b"orphan")
        directory = model_dir / "directory.json"
        directory.mkdir()

        self.assertEqual(
            self.cache.remove_under("clip-vit-b32", [excluded]), 2
        )

        self.assertFalse(self.cache.path_for("clip-vit-b32", blocked).exists())
        self.assertFalse(broken.exists())
        self.assertFalse(broken_vector.exists())
        self.assertTrue(directory.is_dir())

    def test_remove_under_skips_sidecars_that_cannot_be_read(self):
        excluded = Path(self.temp.name) / "photos"
        excluded.mkdir()
        blocked = excluded / "trip.jpg"
        blocked.write_bytes(b"blocked")
        self.cache.store("clip-vit-b32", blocked, np.array([1.0, 0.0]))
        vector = self.cache.path_for("clip-vit-b32", blocked)
        sidecar = vector.with_suffix(".json")
        real_read_text = Path.read_text

        def failing_read_text(path, *args, **kwargs):
            if path == sidecar:
                raise PermissionError(13, "temporarily unavailable")
            return real_read_text(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", failing_read_text):
            removed = self.cache.remove_under(
                "clip-vit-b32", [excluded]
            )

        self.assertEqual(removed, 0)
        self.assertTrue(vector.exists())
        self.assertTrue(sidecar.exists())

    def test_remove_under_returns_zero_without_matches_or_a_cache(self):
        missing = Path(self.temp.name) / "missing"
        excluded = Path(self.temp.name) / "photos"
        excluded.mkdir()
        blocked = excluded / "trip.jpg"
        blocked.write_bytes(b"blocked")
        self.cache.store("clip-vit-b32", blocked, np.array([1.0, 0.0]))

        self.assertEqual(
            self.cache.remove_under("clip-vit-b32", [missing]), 0
        )
        self.assertEqual(self.cache.remove_under("clip-vit-b32", []), 0)
        self.assertEqual(
            self.cache.remove_under("other-model", [excluded]), 0
        )

    def test_remove_under_honours_cancel(self):
        excluded = Path(self.temp.name) / "photos"
        excluded.mkdir()
        blocked = excluded / "trip.jpg"
        blocked.write_bytes(b"blocked")
        self.cache.store("clip-vit-b32", blocked, np.array([1.0, 0.0]))
        cancel = threading.Event()
        cancel.set()

        self.assertEqual(
            self.cache.remove_under(
                "clip-vit-b32", [excluded], cancel=cancel
            ),
            0,
        )
        self.assertIsNotNone(self.cache.load("clip-vit-b32", blocked))

    def test_clear_removes_one_model(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        self.cache.clear("clip-vit-b32")
        self.assertIsNone(self.cache.load("clip-vit-b32", self.image))

    def test_stats_counts_entries_and_all_files_for_one_model(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        second = Path(self.temp.name) / "second.jpg"
        second.write_bytes(b"second")
        self.cache.store("clip-vit-b32", second, np.array([0.0, 1.0]))

        directory = self.root / "clip-vit-b32"
        expected_bytes = sum(
            path.stat().st_size for path in directory.iterdir()
        )
        stats = self.cache.stats("clip-vit-b32")

        self.assertIsInstance(stats, CacheStats)
        self.assertEqual(stats.entries, 2)
        self.assertEqual(stats.bytes, expected_bytes)
        self.assertGreater(stats.bytes, 0)

    def test_stats_filters_by_model(self):
        self.cache.store("clip-vit-b32", self.image, np.array([1.0, 0.0]))
        other = Path(self.temp.name) / "other.jpg"
        other.write_bytes(b"other")
        self.cache.store("other-model", other, np.array([1.0, 0.0]))

        self.assertEqual(self.cache.stats("clip-vit-b32").entries, 1)
        self.assertEqual(self.cache.stats("other-model").entries, 1)
        all_stats = self.cache.stats()
        self.assertEqual(all_stats.entries, 2)
        self.assertGreater(all_stats.bytes, 0)

    def test_stats_of_missing_directory_is_zero(self):
        missing = self.cache.stats("clip-vit-b32")
        self.assertEqual(missing, CacheStats(entries=0, bytes=0))

        self.root.joinpath("other-model").mkdir(parents=True)
        self.assertEqual(
            self.cache.stats("clip-vit-b32"), CacheStats(entries=0, bytes=0)
        )
        self.assertEqual(self.cache.stats(), CacheStats(entries=0, bytes=0))


class CacheRootTests(unittest.TestCase):
    def test_env_override(self):
        with mock.patch.dict(
            os.environ,
            {"CIS_EMBEDDING_DIR": "/tmp/custom-embeddings"},
            clear=False,
        ):
            self.assertEqual(
                default_cache_root(), Path("/tmp/custom-embeddings")
            )

    def test_legacy_env_override_is_honoured(self):
        with mock.patch.dict(
            os.environ,
            {"FANART_SORT_EMBEDDING_DIR": "/tmp/legacy-embeddings"},
            clear=False,
        ):
            os.environ.pop("CIS_EMBEDDING_DIR", None)
            self.assertEqual(
                default_cache_root(), Path("/tmp/legacy-embeddings")
            )

    def test_xdg_cache_home(self):
        env = {
            "XDG_CACHE_HOME": "/tmp/xdg-cache",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("CIS_EMBEDDING_DIR", None)
            self.assertEqual(
                default_cache_root(),
                Path("/tmp/xdg-cache/cis/embeddings"),
            )

    def test_relative_xdg_cache_home_is_ignored(self):
        env = {
            "XDG_CACHE_HOME": "relative-cache",
            "HOME": "/tmp/test-home",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("CIS_EMBEDDING_DIR", None)
            self.assertEqual(
                default_cache_root(),
                Path("/tmp/test-home/.cache/cis/embeddings"),
            )


if __name__ == "__main__":
    unittest.main()
