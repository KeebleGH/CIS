"""Headless tests for the source-folder tree helpers.

The widget itself needs a display, but the filtering, sorting, path and child
model decisions are plain methods.  Building an uninitialised panel lets us
exercise them without GTK widgets.
"""

import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import gi

    gi.require_version("Gtk", "4.0")
    from gi.repository import Gio, Gtk

    from fanartsort.source_tree import (
        SourceTreePanel,
        filter_info,
        sort_info,
    )
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    SourceTreePanel = None  # type: ignore[assignment]
    filter_info = None  # type: ignore[assignment]
    sort_info = None  # type: ignore[assignment]


def file_info(name, *, is_dir=True, hidden=False):
    info = Gio.FileInfo()
    info.set_name(name)
    info.set_file_type(
        Gio.FileType.DIRECTORY if is_dir else Gio.FileType.REGULAR
    )
    info.set_is_hidden(hidden)
    return info


class FakeEntry:
    def __init__(self, text=""):
        self.text = text
        self.classes = set()

    def get_text(self):
        return self.text

    def add_css_class(self, name):
        self.classes.add(name)

    def remove_css_class(self, name):
        self.classes.discard(name)

    def set_text(self, text):
        self.text = text


class FakeModel:
    def __init__(self, items):
        self.items = list(items)

    def get_n_items(self):
        return len(self.items)

    def get_item(self, position):
        return self.items[position]


class FakeParent:
    def __init__(self):
        self.requested = []

    def get_child_row(self, position):
        self.requested.append(position)
        return f"row-{position}"


class FakeRow:
    def __init__(self, info):
        self.info = info

    def get_item(self):
        return self.info


class FakeContent:
    def __init__(self, row):
        self._folder_row = row


class FakeSelection:
    def __init__(self, item):
        self.item = item

    def get_item(self, position):
        return self.item


@unittest.skipIf(SourceTreePanel is None, "GTK is not available")
class SourceTreeHelperTests(unittest.TestCase):
    def panel(self):
        return SourceTreePanel.__new__(SourceTreePanel)

    def test_filter_keeps_only_visible_directories(self):
        self.assertTrue(filter_info(file_info("Art")))
        self.assertFalse(filter_info(file_info(".hidden")))
        self.assertFalse(filter_info(file_info("notes.txt", is_dir=False)))
        self.assertFalse(filter_info(object()))

    def test_sort_uses_natural_order(self):
        first = file_info("chapter 2")
        second = file_info("chapter 10")

        self.assertLess(sort_info(first, second), 0)
        self.assertGreater(sort_info(second, first), 0)
        self.assertEqual(sort_info(first, file_info("chapter 2")), 0)

    def test_child_lookup_accepts_raw_file_info_items(self):
        panel = self.panel()
        parent = FakeParent()
        model = FakeModel(
            [file_info("First"), file_info("Second")]
        )

        row = SourceTreePanel._find_child_row(parent, model, "Second")

        self.assertEqual(row, "row-1")
        self.assertEqual(parent.requested, [1])

    def test_child_lookup_returns_none_for_an_unknown_name(self):
        panel = self.panel()
        parent = FakeParent()

        row = SourceTreePanel._find_child_row(
            parent, FakeModel([file_info("First")]), "Missing"
        )

        self.assertIsNone(row)
        self.assertEqual(parent.requested, [])

    def test_create_child_model_uses_the_directory_file(self):
        panel = self.panel()
        panel._make_filtered_model = lambda folder: folder.get_path()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            info = file_info("nested")
            info.set_attribute_object(
                "standard::file", Gio.File.new_for_path(str(root))
            )

            model = SourceTreePanel._create_child_model(panel, info)

        self.assertEqual(model, str(root))

    def test_create_child_model_skips_folders_without_subfolders(self):
        panel = self.panel()
        panel._make_filtered_model = lambda folder: folder.get_path()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = file_info("empty")
            info.set_attribute_object(
                "standard::file", Gio.File.new_for_path(str(root))
            )

            model = SourceTreePanel._create_child_model(panel, info)

        self.assertIsNone(model)

    def test_create_child_model_rejects_items_without_a_file(self):
        panel = self.panel()
        panel._make_filtered_model = lambda folder: folder.get_path()

        self.assertIsNone(
            SourceTreePanel._create_child_model(panel, file_info("Art"))
        )
        self.assertIsNone(
            SourceTreePanel._create_child_model(panel, object())
        )

    def test_clicking_a_row_opens_its_folder(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            info = file_info("Art")
            info.set_attribute_object(
                "standard::file", Gio.File.new_for_path(str(folder))
            )
            content = FakeContent(FakeRow(info))

            SourceTreePanel._on_content_clicked(
                panel, None, 1, 0.0, 0.0, content
            )

        self.assertEqual(opened, [folder])

    def test_click_activates_for_any_press_count(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            info = file_info("Art")
            info.set_attribute_object(
                "standard::file", Gio.File.new_for_path(str(folder))
            )
            content = FakeContent(FakeRow(info))

            SourceTreePanel._on_content_clicked(
                panel, None, 2, 0.0, 0.0, content
            )

        self.assertEqual(opened, [folder])

    def test_clicking_a_row_without_a_file_does_nothing(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append

        content = FakeContent(FakeRow(file_info("Art")))

        SourceTreePanel._on_content_clicked(
            panel, None, 1, 0.0, 0.0, content
        )

        self.assertEqual(opened, [])

    def test_row_activate_dispatches_the_selected_tree_row(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            info = file_info("Art")
            info.set_attribute_object(
                "standard::file", Gio.File.new_for_path(str(folder))
            )
            store = Gio.ListStore.new(Gio.FileInfo)
            store.append(info)
            model = Gtk.TreeListModel.new(
                store, False, False, lambda _info: None
            )
            panel.selection = FakeSelection(model.get_item(0))

            SourceTreePanel._on_row_activate(panel, None, 0)

        self.assertEqual(opened, [folder])

    def test_row_activate_ignores_non_tree_rows(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append
        panel.selection = FakeSelection(object())

        SourceTreePanel._on_row_activate(panel, None, 0)

        self.assertEqual(opened, [])

    def test_path_bar_wires_crumbs_to_folder_activation(self):
        source = inspect.getsource(SourceTreePanel.__init__)

        self.assertIn(
            "on_crumb_activated=self._on_folder_activated", source
        )

    def test_path_entry_resolves_relative_paths_against_home(self):
        panel = self.panel()
        panel.path_entry = FakeEntry(" Art/Unsorted ")
        panel._on_error = self.fail
        opened = []
        panel._on_folder_activated = opened.append

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            target = home / "Art" / "Unsorted"
            target.mkdir(parents=True)
            panel._home = home

            accepted = SourceTreePanel._on_path_activate(panel)

        self.assertTrue(accepted)
        self.assertEqual(opened, [target.resolve()])
        self.assertNotIn("error", panel.path_entry.classes)

    def test_path_entry_reports_missing_folders(self):
        panel = self.panel()
        panel.path_entry = FakeEntry("Missing")
        errors = []
        panel._on_error = errors.append
        opened = []
        panel._on_folder_activated = opened.append

        with tempfile.TemporaryDirectory() as tmp:
            panel._home = Path(tmp)
            accepted = SourceTreePanel._on_path_activate(panel)

        self.assertFalse(accepted)
        self.assertEqual(opened, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("Not a folder", errors[0])
        self.assertIn("error", panel.path_entry.classes)

    def test_empty_path_entry_is_rejected(self):
        panel = self.panel()
        panel._home = Path("/tmp")
        panel.path_entry = FakeEntry("   ")
        errors = []
        panel._on_error = errors.append
        opened = []
        panel._on_folder_activated = opened.append

        accepted = SourceTreePanel._on_path_activate(panel)

        self.assertFalse(accepted)
        self.assertEqual(opened, [])
        self.assertEqual(errors, ["Folder path can't be empty."])
        self.assertIn("error", panel.path_entry.classes)

    def test_unexpandable_home_path_is_reported(self):
        panel = self.panel()
        panel._home = Path("/tmp")
        panel.path_entry = FakeEntry("~fanart-sort-no-such-user/file")
        errors = []
        panel._on_error = errors.append
        opened = []
        panel._on_folder_activated = opened.append

        accepted = SourceTreePanel._on_path_activate(panel)

        self.assertFalse(accepted)
        self.assertEqual(opened, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("expand", errors[0])
        self.assertIn("error", panel.path_entry.classes)

    def test_set_current_folder_none_clears_the_path_bar(self):
        panel = self.panel()
        shown = []
        revealed = []
        panel.path_bar = SimpleNamespace(set_path=shown.append)
        panel.reveal = revealed.append

        SourceTreePanel.set_current_folder(panel, None)

        self.assertEqual(shown, [None])
        self.assertEqual(revealed, [None])


if __name__ == "__main__":
    unittest.main()
