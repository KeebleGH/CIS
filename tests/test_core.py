import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fanartsort.core import (
    MoveRecord,
    create_folder,
    find_folders,
    find_folders_recursive,
    find_images,
    find_images_recursive,
    has_visible_subfolder,
    is_within,
    matches_query,
    move_image,
    natural_key,
    resolve_path,
    resolve_path_input,
    undo_move,
    unique_destination,
    validate_folder_name,
)


class NaturalKeyTests(unittest.TestCase):
    def test_numbers_sort_numerically(self):
        names = ["a10.jpg", "a2.jpg", "a1.jpg"]
        self.assertEqual(
            sorted(names, key=natural_key),
            ["a1.jpg", "a2.jpg", "a10.jpg"],
        )

    def test_text_is_case_insensitive(self):
        names = ["Beta.png", "alpha.png"]
        self.assertEqual(sorted(names, key=natural_key), ["alpha.png", "Beta.png"])

    def test_mixed_names(self):
        names = ["chapter 2 page 10.jpg", "chapter 10 page 1.jpg", "chapter 2 page 2.jpg"]
        self.assertEqual(
            sorted(names, key=natural_key),
            [
                "chapter 2 page 2.jpg",
                "chapter 2 page 10.jpg",
                "chapter 10 page 1.jpg",
            ],
        )


class FindImagesTests(unittest.TestCase):
    def test_filters_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "a10.jpg").write_bytes(b"10")
            (folder / "a2.JPG").write_bytes(b"2")
            (folder / "b1.webp").write_bytes(b"1")
            (folder / ".hidden.jpg").write_bytes(b"hidden")
            (folder / "notes.txt").write_bytes(b"text")
            (folder / "fake.png").mkdir()

            found = find_images(folder)
            self.assertEqual(
                [path.name for path in found],
                ["a2.JPG", "a10.jpg", "b1.webp"],
            )

    def test_empty_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(find_images(Path(tmp)), [])

    def test_missing_folder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                find_images(Path(tmp) / "nope")


class FindImagesRecursiveTests(unittest.TestCase):
    def test_walks_subfolders_and_skips_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a2.jpg").write_bytes(b"2")
            nested = root / "nested"
            nested.mkdir()
            (nested / "a10.png").write_bytes(b"10")
            (nested / "a1.webp").write_bytes(b"1")
            hidden = root / ".hidden"
            hidden.mkdir()
            (hidden / "secret.jpg").write_bytes(b"secret")
            (nested / ".also-hidden.png").write_bytes(b"hidden")
            (nested / "notes.txt").write_bytes(b"text")

            found = find_images_recursive(root)
            self.assertEqual(
                [path.relative_to(root).as_posix() for path in found],
                ["a2.jpg", "nested/a1.webp", "nested/a10.png"],
            )

    def test_missing_folder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                find_images_recursive(Path(tmp) / "nope")

    def test_skip_dir_prunes_the_whole_subtree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jpg").write_bytes(b"a")
            keep = root / "keep"
            keep.mkdir()
            (keep / "b.jpg").write_bytes(b"b")
            skipped = root / "skip"
            nested = skipped / "nested"
            nested.mkdir(parents=True)
            (skipped / "c.jpg").write_bytes(b"c")
            (nested / "d.jpg").write_bytes(b"d")
            visited = []

            def skip_dir(path):
                visited.append(path)
                return path.name == "skip"

            found = find_images_recursive(root, skip_dir=skip_dir)

            self.assertEqual(
                [path.relative_to(root).as_posix() for path in found],
                ["a.jpg", "keep/b.jpg"],
            )
            self.assertIn(root / "skip", visited)
            self.assertNotIn(root / "skip" / "nested", visited)

    def test_cancel_aborts_the_walk(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jpg").write_bytes(b"a")
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(InterruptedError):
                find_images_recursive(root, cancel=cancel)

    def test_nested_error_keeps_readable_siblings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.jpg"
            good.write_bytes(b"good")

            def fake_walk(_folder, onerror=None, followlinks=False):
                if onerror is not None:
                    onerror(PermissionError("denied"))
                yield root, [], ["good.jpg"]

            errors: list[str] = []
            with mock.patch(
                "fanartsort.core.os.walk", side_effect=fake_walk
            ):
                found = find_images_recursive(root, errors=errors)
            self.assertEqual(found, [good])
            self.assertEqual(len(errors), 1)
            self.assertIn("denied", errors[0])


class FindFoldersTests(unittest.TestCase):
    def test_sorted_visible_folders_with_source_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "haikyuu"
            source = root / "Unsorted"
            source.mkdir(parents=True)
            for name in ("Hinata Shoyo", "Tobio Kageyama", "a10", "a2", ".hidden"):
                (root / name).mkdir()
            (root / "notes.txt").write_text("x", encoding="utf-8")

            found = [path.name for path in find_folders(root, exclude=source)]
            self.assertEqual(
                found,
                ["a2", "a10", "Hinata Shoyo", "Tobio Kageyama"],
            )
            self.assertIn("Unsorted", [path.name for path in find_folders(root)])

    def test_self_referential_child_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "collection"
            root.mkdir()
            (root / "Real").mkdir()
            (root / "Self").symlink_to(root, target_is_directory=True)

            found = [path.name for path in find_folders(root)]

            self.assertEqual(found, ["Real"])

    def test_missing_root_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                find_folders(Path(tmp) / "nope")


class FindFoldersRecursiveTests(unittest.TestCase):
    def relative(self, root, folders):
        return [path.relative_to(root).as_posix() for path in folders]

    def test_discovers_nested_folders_depth_first_in_natural_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b10").mkdir()
            (root / "b2" / "nested" / "leaf").mkdir(parents=True)
            (root / "a" / "a10").mkdir(parents=True)
            (root / "a" / "a2").mkdir()
            (root / ".hidden" / "secret").mkdir(parents=True)
            (root / "a" / ".hidden-child").mkdir()
            (root / "notes.txt").write_text("x", encoding="utf-8")

            found = find_folders_recursive(root)

            self.assertEqual(
                self.relative(root, found),
                [
                    "a",
                    "a/a2",
                    "a/a10",
                    "b2",
                    "b2/nested",
                    "b2/nested/leaf",
                    "b10",
                ],
            )

    def test_exclude_skips_its_whole_subtree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "keep" / "nested").mkdir(parents=True)
            excluded = root / "collection" / "Unsorted"
            (excluded / "inner" / "deep").mkdir(parents=True)
            (root / "collection" / "Other").mkdir()
            (root / "alias").symlink_to(
                excluded, target_is_directory=True
            )

            found = find_folders_recursive(root, exclude=excluded)

            self.assertEqual(
                self.relative(root, found),
                [
                    "collection",
                    "collection/Other",
                    "keep",
                    "keep/nested",
                ],
            )

    def test_symlink_loops_are_visited_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "Real"
            (real / "Child").mkdir(parents=True)
            (root / "Self").symlink_to(root, target_is_directory=True)
            left = root / "Left"
            right = root / "Right"
            left.mkdir()
            right.mkdir()
            (left / "to-right").symlink_to(
                right, target_is_directory=True
            )
            (right / "to-left").symlink_to(
                left, target_is_directory=True
            )

            found = find_folders_recursive(root)

            self.assertEqual(
                self.relative(root, found),
                ["Left", "Left/to-right", "Real", "Real/Child"],
            )
            resolved = [path.resolve() for path in found]
            self.assertEqual(len(resolved), len(set(resolved)))

    def test_missing_root_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                find_folders_recursive(Path(tmp) / "nope")

    @unittest.skipIf(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        "permission bits do not stop root",
    )
    def test_unreadable_root_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            root.mkdir()
            root.chmod(0)
            try:
                with self.assertRaises(OSError):
                    find_folders_recursive(root)
            finally:
                root.chmod(0o700)

    @unittest.skipIf(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        "permission bits do not stop root",
    )
    def test_unreadable_subfolder_is_listed_but_not_descended(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blocked = root / "blocked"
            (blocked / "inside").mkdir(parents=True)
            (root / "good" / "nested").mkdir(parents=True)
            blocked.chmod(0o300)
            try:
                shallow = find_folders(root)
                found = find_folders_recursive(root)
            finally:
                blocked.chmod(0o700)

            self.assertEqual(
                self.relative(root, shallow), ["blocked", "good"]
            )
            self.assertEqual(
                self.relative(root, found),
                ["blocked", "good", "good/nested"],
            )


class MoveImageTests(unittest.TestCase):
    def test_move_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "unsorted"
            target = root / "Hinata Shoyo"
            source.mkdir()
            target.mkdir()

            first = source / "pic.jpg"
            first.write_bytes(b"one")
            destination = move_image(first, target)
            self.assertEqual(destination, target / "pic.jpg")
            self.assertFalse(first.exists())
            self.assertEqual(destination.read_bytes(), b"one")

            second = source / "pic.jpg"
            second.write_bytes(b"two")
            destination = move_image(second, target)
            self.assertEqual(destination.name, "pic (2).jpg")
            self.assertEqual(destination.read_bytes(), b"two")
            self.assertEqual((target / "pic.jpg").read_bytes(), b"one")

    def test_unique_destination_skips_taken_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "pic.jpg").write_bytes(b"a")
            (folder / "pic (2).jpg").write_bytes(b"b")
            self.assertEqual(
                unique_destination(folder, "pic.jpg").name,
                "pic (3).jpg",
            )

    def test_missing_destination_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "pic.jpg"
            image.write_bytes(b"x")
            with self.assertRaises(NotADirectoryError):
                move_image(image, root / "nope")
            self.assertTrue(image.exists())


class UndoMoveTests(unittest.TestCase):
    def test_undo_restores_original_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_folder = root / "unsorted"
            target = root / "Hinata Shoyo"
            source_folder.mkdir()
            target.mkdir()

            image = source_folder / "pic.jpg"
            image.write_bytes(b"one")
            destination = move_image(image, target)

            restored = undo_move(MoveRecord(image, destination))
            self.assertEqual(restored, image)
            self.assertEqual(restored.read_bytes(), b"one")
            self.assertFalse(destination.exists())

    def test_undo_after_collision_restores_original_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_folder = root / "unsorted"
            target = root / "Hinata Shoyo"
            source_folder.mkdir()
            target.mkdir()

            (target / "pic.jpg").write_bytes(b"old")
            image = source_folder / "pic.jpg"
            image.write_bytes(b"new")

            destination = move_image(image, target)
            self.assertEqual(destination.name, "pic (2).jpg")

            restored = undo_move(MoveRecord(image, destination))
            self.assertEqual(restored, image)
            self.assertEqual(restored.read_bytes(), b"new")
            self.assertEqual((target / "pic.jpg").read_bytes(), b"old")
            self.assertFalse(destination.exists())

    def test_undo_missing_moved_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = MoveRecord(root / "unsorted" / "pic.jpg", root / "gone.jpg")
            with self.assertRaises(FileNotFoundError):
                undo_move(record)


class ValidateFolderNameTests(unittest.TestCase):
    def test_strips_surrounding_whitespace(self):
        self.assertEqual(validate_folder_name("  Hinata  "), "Hinata")

    def test_accepts_ordinary_names(self):
        self.assertEqual(
            validate_folder_name("Hinata Shoyo"), "Hinata Shoyo"
        )

    def test_rejects_empty_names(self):
        for name in ("", "   ", "\t"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    validate_folder_name(name)

    def test_rejects_dots(self):
        for name in (".", "..", ".hidden"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    validate_folder_name(name)

    def test_rejects_path_separators(self):
        with self.assertRaises(ValueError):
            validate_folder_name("a/b")

    def test_rejects_nul(self):
        with self.assertRaises(ValueError):
            validate_folder_name("a\0b")


class CreateFolderTests(unittest.TestCase):
    def test_creates_one_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = create_folder(root, "example")
            self.assertEqual(folder, root / "example")
            self.assertTrue(folder.is_dir())

    def test_existing_folder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example").mkdir()
            with self.assertRaises(FileExistsError):
                create_folder(root, "example")

    def test_invalid_name_raises_before_touching_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                create_folder(root, "../escape")
            self.assertEqual(list(root.iterdir()), [])

    def test_missing_root_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(OSError):
                create_folder(root / "nope", "example")


class CreateFolderUndoTests(unittest.TestCase):
    def test_undo_keeps_the_created_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "unsorted"
            source.mkdir()
            image = source / "pic.jpg"
            image.write_bytes(b"image")

            target = create_folder(root, "example")
            destination = move_image(image, target)
            restored = undo_move(MoveRecord(image, destination))

            self.assertEqual(restored, image)
            self.assertTrue(target.is_dir())
            self.assertEqual(list(target.iterdir()), [])


class ResolvePathTests(unittest.TestCase):
    def test_resolves_existing_symlink_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "real.jpg"
            target.write_bytes(b"image")
            link = root / "link.jpg"
            link.symlink_to(target)

            self.assertEqual(resolve_path(link), target.resolve())

    def test_missing_path_is_resolved_without_strictness(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing" / "image.jpg"
            self.assertEqual(resolve_path(missing), missing.resolve())

    def test_filesystem_errors_fall_back_to_the_original_path(self):
        path = Path("/some/unavailable/image.jpg")
        for error in (OSError("unavailable"), RuntimeError("loop")):
            with mock.patch.object(Path, "resolve", side_effect=error):
                self.assertEqual(resolve_path(path), path)

    def test_unusable_path_falls_back_to_the_original_path(self):
        path = Path("/tmp/embedded\0nul.jpg")
        with mock.patch.object(
            Path, "resolve", side_effect=ValueError("embedded null")
        ):
            self.assertEqual(resolve_path(path), path)


class IsWithinTests(unittest.TestCase):
    def test_root_and_descendants_are_within(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "photos"
            nested = root / "trip" / "day1"
            nested.mkdir(parents=True)

            self.assertTrue(is_within(root, root))
            self.assertTrue(is_within(nested, root))
            self.assertTrue(is_within(root / "trip", root))

    def test_siblings_and_ancestors_are_not_within(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "photos"
            root.mkdir()
            sibling = Path(tmp) / "videos"
            sibling.mkdir()

            self.assertFalse(is_within(sibling, root))
            self.assertFalse(is_within(root.parent, root))
            self.assertFalse(is_within(root / ".." / "videos", root))

    def test_symlinks_are_resolved_before_comparing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "photos"
            real = root / "real"
            real.mkdir(parents=True)
            link = Path(tmp) / "shortcut"
            link.symlink_to(real, target_is_directory=True)

            self.assertTrue(is_within(link / "image.jpg", root))
            self.assertTrue(is_within(link, real))

    def test_unresolvable_paths_still_compare_lexically(self):
        path = Path("/some/unavailable/image.jpg")
        root = Path("/some/unavailable")

        with mock.patch.object(Path, "resolve", side_effect=OSError("gone")):
            self.assertTrue(is_within(path, root))
            self.assertFalse(is_within(root, path))


class ResolvePathInputTests(unittest.TestCase):
    def test_strips_and_resolves_relative_to_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "home"
            base.mkdir()
            expected = (base / "Art" / "Unsorted").resolve()

            self.assertEqual(
                resolve_path_input("  Art/Unsorted  ", base), expected
            )

    def test_expands_home(self):
        expected = Path("~/Pictures").expanduser().resolve()
        self.assertEqual(
            resolve_path_input("~/Pictures", Path("/tmp")), expected
        )

    def test_absolute_input_ignores_the_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            absolute = Path(tmp) / "somewhere"
            self.assertEqual(
                resolve_path_input(str(absolute), Path("/")),
                absolute.resolve(),
            )

    def test_empty_input_raises(self):
        for text in ("", "   ", "\t"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    resolve_path_input(text, Path("/tmp"))

    def test_unknown_user_is_reported_as_a_value_error(self):
        with self.assertRaises(ValueError):
            resolve_path_input(
                "~fanart-sort-no-such-user/file", Path("/tmp")
            )


class HasVisibleSubfolderTests(unittest.TestCase):
    def test_true_for_a_visible_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            self.assertTrue(has_visible_subfolder(root))

    def test_ignores_files_and_hidden_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text("x", encoding="utf-8")
            (root / ".hidden").mkdir()
            self.assertFalse(has_visible_subfolder(root))

    def test_ignores_a_self_referential_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Self").symlink_to(root, target_is_directory=True)
            self.assertFalse(has_visible_subfolder(root))

    def test_counts_a_real_folder_next_to_a_self_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Art").mkdir()
            (root / "Self").symlink_to(root, target_is_directory=True)
            self.assertTrue(has_visible_subfolder(root))

    def test_false_for_missing_or_non_folder_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file_path = root / "notes.txt"
            file_path.write_text("x", encoding="utf-8")

            self.assertFalse(has_visible_subfolder(root / "missing"))
            self.assertFalse(has_visible_subfolder(file_path))

    def test_scan_errors_are_reported_as_false(self):
        with mock.patch(
            "fanartsort.core.os.scandir", side_effect=OSError("denied")
        ):
            self.assertFalse(has_visible_subfolder(Path("/unreadable")))

    def test_scan_stops_at_the_first_visible_subfolder(self):
        class Entry:
            def __init__(self, name, is_dir=True):
                self.name = name
                self._is_dir = is_dir

            def is_dir(self):
                return self._is_dir

        scanned = []

        class Scan:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                for entry in (
                    Entry(".hidden"),
                    Entry("file.txt", is_dir=False),
                    Entry("match"),
                    Entry("later"),
                ):
                    scanned.append(entry.name)
                    yield entry

        with mock.patch(
            "fanartsort.core.os.scandir", return_value=Scan()
        ):
            self.assertTrue(has_visible_subfolder(Path("/any")))

        self.assertEqual(scanned, [".hidden", "file.txt", "match"])


class MatchesQueryTests(unittest.TestCase):
    def test_empty_query_matches(self):
        self.assertTrue(matches_query("Hinata Shoyo", ""))
        self.assertTrue(matches_query("Hinata Shoyo", "   "))

    def test_substring_case_insensitive(self):
        self.assertTrue(matches_query("Hinata Shoyo", "hinata"))
        self.assertTrue(matches_query("Hinata Shoyo", "SHOYO"))

    def test_tokens_in_any_order(self):
        self.assertTrue(matches_query("Hinata Shoyo", "sho hin"))

    def test_all_tokens_must_match(self):
        self.assertFalse(matches_query("Hinata Shoyo", "hinata kageyama"))

    def test_no_match(self):
        self.assertFalse(matches_query("Karasuno", "nekoma"))


if __name__ == "__main__":
    unittest.main()
