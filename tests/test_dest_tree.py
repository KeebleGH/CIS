"""Headless tests for the destination-folder tree helpers.

The widget itself needs a display, but the filtering and click-dispatch
decisions are plain methods.  Building an uninitialised panel lets us exercise
them without GTK widgets.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import gi

    gi.require_version("Gtk", "4.0")
    from gi.repository import Gio, Gtk

    from fanartsort.dest_tree import DestTreePanel
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    DestTreePanel = None  # type: ignore[assignment]


def file_info(name, *, path=None, is_dir=True, hidden=False):
    info = Gio.FileInfo()
    info.set_name(name)
    info.set_file_type(
        Gio.FileType.DIRECTORY if is_dir else Gio.FileType.REGULAR
    )
    info.set_is_hidden(hidden)
    if path is not None:
        info.set_attribute_object(
            "standard::file", Gio.File.new_for_path(str(path))
        )
    return info


class FakeRow:
    def __init__(self, *, expanded=False, info=None):
        self.expanded = expanded
        self.info = info
        self.set_calls = []

    def get_item(self):
        return self.info

    def get_expanded(self):
        return self.expanded

    def set_expanded(self, value):
        self.expanded = value
        self.set_calls.append(value)


class FakeContent:
    def __init__(self, row):
        self._folder_row = row


class FakeSelection:
    def __init__(self):
        self.model = object()

    def set_model(self, model):
        self.model = model


@unittest.skipIf(DestTreePanel is None, "GTK is not available")
class DestTreeFilterTests(unittest.TestCase):
    def panel(self, *, excluded=None):
        panel = DestTreePanel.__new__(DestTreePanel)
        panel._excluded = excluded
        return panel

    def listing(self, path):
        return Gio.File.new_for_path(str(path))

    def test_filter_rejects_hidden_folders_and_files(self):
        panel = self.panel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            listing = self.listing(root)

            self.assertFalse(
                DestTreePanel._filter_info(
                    panel, file_info(".hidden", path=root / ".hidden"), listing
                )
            )
            self.assertFalse(
                DestTreePanel._filter_info(
                    panel,
                    file_info(
                        "notes.txt",
                        path=root / "notes.txt",
                        is_dir=False,
                    ),
                    listing,
                )
            )
            self.assertFalse(
                DestTreePanel._filter_info(panel, object(), listing)
            )

    def test_filter_requires_a_backing_file_for_path_checks(self):
        panel = self.panel()
        with tempfile.TemporaryDirectory() as tmp:
            listing = self.listing(Path(tmp))

            self.assertFalse(
                DestTreePanel._filter_info(
                    panel, file_info("Art"), listing
                )
            )

    def test_filter_excludes_the_source_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "Unsorted"
            art = root / "Art"
            source.mkdir()
            art.mkdir()
            panel = self.panel(excluded=source)
            listing = self.listing(root)

            self.assertFalse(
                DestTreePanel._filter_info(
                    panel, file_info("Unsorted", path=source), listing
                )
            )
            self.assertTrue(
                DestTreePanel._filter_info(
                    panel, file_info("Art", path=art), listing
                )
            )

    def test_filter_excludes_a_symlink_that_resolves_to_the_listed_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self_link = root / "Self"
            art = root / "Art"
            art.mkdir()
            self_link.symlink_to(root, target_is_directory=True)
            panel = self.panel()
            listing = self.listing(root)

            self.assertFalse(
                DestTreePanel._filter_info(
                    panel, file_info("Self", path=self_link), listing
                )
            )
            self.assertTrue(
                DestTreePanel._filter_info(
                    panel, file_info("Art", path=art), listing
                )
            )

    def test_filter_excludes_a_symlink_to_an_ancestor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "Sub"
            child = sub / "Child"
            child.mkdir(parents=True)
            up = sub / "Up"
            up.symlink_to(root, target_is_directory=True)
            panel = self.panel()
            listing = self.listing(sub)

            self.assertFalse(
                DestTreePanel._filter_info(
                    panel, file_info("Up", path=up), listing
                )
            )
            self.assertTrue(
                DestTreePanel._filter_info(
                    panel, file_info("Child", path=child), listing
                )
            )

    def test_filter_falls_back_to_absolute_paths_when_resolution_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "Unsorted"
            source.mkdir()
            panel = self.panel(excluded=source)
            listing = self.listing(root)
            info = file_info("Unsorted", path=source)

            with mock.patch.object(
                Path, "resolve", side_effect=OSError("symlink loop")
            ):
                self.assertFalse(
                    DestTreePanel._filter_info(panel, info, listing)
                )


@unittest.skipIf(DestTreePanel is None, "GTK is not available")
class DestTreeClickTests(unittest.TestCase):
    def panel(self):
        panel = DestTreePanel.__new__(DestTreePanel)
        panel._toggle_on_single_click = True
        return panel

    def test_first_click_toggles_expansion(self):
        panel = self.panel()
        row = FakeRow(expanded=False)
        content = FakeContent(row)

        DestTreePanel._on_content_clicked(
            panel, None, 1, 0.0, 0.0, content
        )
        self.assertTrue(row.expanded)

        DestTreePanel._on_content_clicked(
            panel, None, 1, 0.0, 0.0, content
        )
        self.assertFalse(row.expanded)
        self.assertEqual(row.set_calls, [True, False])

    def test_double_click_does_not_toggle_twice(self):
        panel = self.panel()
        row = FakeRow(expanded=False)
        content = FakeContent(row)

        DestTreePanel._on_content_clicked(
            panel, None, 2, 0.0, 0.0, content
        )

        self.assertFalse(row.expanded)
        self.assertEqual(row.set_calls, [])

    def test_clicking_without_a_bound_row_is_harmless(self):
        panel = self.panel()

        DestTreePanel._on_content_clicked(
            panel, None, 1, 0.0, 0.0, FakeContent(None)
        )

    def test_activating_a_row_opens_its_folder(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = FakeRow(
                info=file_info("Art", path=folder)
            )

            DestTreePanel._activate_row(panel, row)

        self.assertEqual(opened, [folder])

    def test_activating_a_row_without_a_file_does_nothing(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append

        DestTreePanel._activate_row(panel, FakeRow(info=file_info("Art")))

        self.assertEqual(opened, [])

    def test_row_activate_dispatches_the_selected_tree_row(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            store = Gio.ListStore.new(Gio.FileInfo)
            store.append(file_info("Art", path=folder))
            model = Gtk.TreeListModel.new(
                store, False, False, lambda _info: None
            )
            row = model.get_item(0)
            panel.selection = SimpleNamespace(
                get_item=lambda position: row
            )

            DestTreePanel._on_row_activate(panel, None, 0)

        self.assertEqual(opened, [folder])

    def test_row_activate_ignores_non_tree_rows(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append
        panel.selection = SimpleNamespace(
            get_item=lambda _position: object()
        )

        DestTreePanel._on_row_activate(panel, None, 0)

        self.assertEqual(opened, [])

    def test_setting_a_root_builds_the_model_chain(self):
        panel = self.panel()
        panel._root = None
        panel._excluded = None
        panel._built = False
        panel.selection = FakeSelection()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            excluded = root / "Unsorted"
            excluded.mkdir()

            DestTreePanel.set_root(panel, root, excluded)

            self.assertEqual(panel._root, root)
            self.assertEqual(panel._excluded, excluded)
            self.assertIsNotNone(panel.root_list)
            self.assertIsNotNone(panel.tree_model)
            self.assertIs(panel.selection.model, panel.tree_model)

            built = panel.tree_model
            DestTreePanel.set_root(panel, root, excluded)
            self.assertIs(panel.tree_model, built)

            DestTreePanel.set_root(panel, root, root / "Art")
            self.assertIsNot(panel.tree_model, built)

    def test_setting_no_root_clears_the_selection_model(self):
        panel = self.panel()
        panel._root = None
        panel._excluded = None
        panel._built = False
        panel.selection = FakeSelection()

        DestTreePanel.set_root(panel, None, None)

        self.assertIsNone(panel.selection.model)
        self.assertIsNone(panel.tree_model)


if __name__ == "__main__":
    unittest.main()
