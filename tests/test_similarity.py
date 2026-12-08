import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

from fanartsort.similarity import ScanCoverage, ScanSnapshot, rank_folders


def vector(similarity: float) -> "np.ndarray":
    """A unit vector whose dot product with [1, 0] is *similarity*."""

    similarity = max(-1.0, min(1.0, similarity))
    return np.array(
        [similarity, (1.0 - similarity * similarity) ** 0.5],
        dtype=np.float32,
    )


@unittest.skipIf(np is None, "numpy required")
class RankFoldersTests(unittest.TestCase):
    def test_ranks_by_mean_of_top_ten(self):
        folder_a = Path("/art/A")
        folder_b = Path("/art/B")
        folder_c = Path("/art/C")
        folder_empty = Path("/art/empty")

        images = {
            folder_a: [Path(f"/art/A/{i}.jpg") for i in range(12)],
            folder_b: [Path("/art/B/1.jpg"), Path("/art/B/2.jpg")],
            folder_c: [Path("/art/C/1.jpg")],
            folder_empty: [],
        }
        vectors = {}
        for i in range(10):
            vectors[images[folder_a][i]] = vector(0.9)
        for i in range(10, 12):
            vectors[images[folder_a][i]] = vector(0.1)
        for path in images[folder_b]:
            vectors[path] = vector(0.95)
        vectors[images[folder_c][0]] = vector(0.5)

        matches = rank_folders(
            vector(1.0), images, vectors, top_folders=3, top_images=10
        )

        self.assertEqual([match.folder for match in matches],
                         [folder_b, folder_a, folder_c])
        self.assertAlmostEqual(matches[0].score, 0.95, places=5)
        self.assertAlmostEqual(matches[1].score, 0.9, places=5)
        self.assertAlmostEqual(matches[2].score, 0.5, places=5)
        self.assertEqual(matches[1].image_count, 12)
        self.assertEqual(matches[1].best_image, images[folder_a][0])

    def test_top_images_changes_the_score(self):
        folder = Path("/art/A")
        images = {folder: [Path(f"/art/A/{i}.jpg") for i in range(4)]}
        vectors = {
            images[folder][0]: vector(0.9),
            images[folder][1]: vector(0.8),
            images[folder][2]: vector(0.7),
            images[folder][3]: vector(0.1),
        }

        top_three = rank_folders(
            vector(1.0), images, vectors, top_images=3
        )[0]
        all_four = rank_folders(
            vector(1.0), images, vectors, top_images=10
        )[0]

        self.assertAlmostEqual(top_three.score, 0.8, places=5)
        self.assertAlmostEqual(all_four.score, 0.625, places=5)

    def test_empty_folders_and_mismatched_vectors_are_skipped(self):
        good = Path("/art/good")
        empty = Path("/art/empty")
        bad = Path("/art/bad")
        images = {
            good: [Path("/art/good/1.jpg")],
            empty: [],
            bad: [Path("/art/bad/1.jpg")],
        }
        vectors = {
            images[good][0]: vector(0.4),
            images[bad][0]: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        }

        matches = rank_folders(vector(1.0), images, vectors)
        self.assertEqual([match.folder for match in matches], [good])

    def test_top_folders_is_capped(self):
        images = {}
        vectors = {}
        for index in range(5):
            folder = Path(f"/art/{index}")
            image = folder / "1.jpg"
            images[folder] = [image]
            vectors[image] = vector(0.1 * index)
        matches = rank_folders(
            vector(1.0), images, vectors, top_folders=2
        )
        self.assertEqual(len(matches), 2)
        self.assertGreaterEqual(matches[0].score, matches[1].score)

    def test_negative_similarity_is_preserved(self):
        folder = Path("/art/A")
        image = folder / "1.jpg"
        match = rank_folders(
            vector(1.0), {folder: [image]}, {image: vector(-0.5)}
        )[0]
        self.assertAlmostEqual(match.score, -0.5, places=5)

    def test_zero_query_returns_nothing(self):
        folder = Path("/art/A")
        image = folder / "1.jpg"
        self.assertEqual(
            rank_folders(
                np.zeros(2, dtype=np.float32),
                {folder: [image]},
                {image: vector(0.5)},
            ),
            (),
        )

    def test_non_finite_query_returns_nothing(self):
        folder = Path("/art/A")
        image = folder / "1.jpg"
        for query in (
            np.array([np.nan, 1.0], dtype=np.float32),
            np.array([np.inf, 1.0], dtype=np.float32),
        ):
            self.assertEqual(
                rank_folders(
                    query, {folder: [image]}, {image: vector(0.5)}
                ),
                (),
            )

    def test_non_finite_vector_is_skipped(self):
        folder = Path("/art/A")
        good = folder / "1.jpg"
        bad = folder / "2.jpg"
        matches = rank_folders(
            vector(1.0),
            {folder: [good, bad]},
            {good: vector(0.5), bad: np.array([np.nan, 1.0])},
        )
        self.assertEqual(matches[0].image_count, 1)
        self.assertEqual(matches[0].best_image, good)

    def test_zero_top_folders_returns_nothing(self):
        folder = Path("/art/A")
        image = folder / "1.jpg"
        self.assertEqual(
            rank_folders(
                vector(1.0),
                {folder: [image]},
                {image: vector(0.5)},
                top_folders=0,
            ),
            (),
        )


class SnapshotTests(unittest.TestCase):
    def test_default_coverage(self):
        snapshot = ScanSnapshot(query=Path("x.jpg"), matches=())
        self.assertEqual(snapshot.coverage.embedded, 0)
        self.assertEqual(snapshot.coverage.total, 0)
        self.assertFalse(snapshot.coverage.complete)
        self.assertIsNone(snapshot.query_error)

    def test_coverage_errors_are_immutable_tuple(self):
        coverage = ScanCoverage(1, 2, False, ("x.jpg: bad",))
        self.assertIsInstance(coverage.errors, tuple)

    def test_query_error_is_carried(self):
        snapshot = ScanSnapshot(
            query=Path("x.jpg"),
            matches=(),
            query_error="could not embed",
        )
        self.assertEqual(snapshot.query_error, "could not embed")


if __name__ == "__main__":
    unittest.main()
