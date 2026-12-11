"""Headless tests for the destination-folder tree helpers.

The widget itself needs a display, but the filtering and click-dispatch
decisions are plain methods.  Building an uninitialised panel lets us exercise
them without GTK widgets.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import gi

    gi.require_version("Gtk", "4.0")
    from gi.repository import Gio, Gtk

    from fanartsort.dest_tree import DestTreePanel
    from fanartsort.source_tree import FolderTreePanel
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    DestTreePanel = None  # type: ignore[assignment]
    FolderTreePanel = None  # type: ignore[assignment]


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
    def __init__(self, item=None):
        self.model = object()
        self.item = item

    def set_model(self, model):
        self.model = model

    def get_item(self, _position):
        return self.item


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
        return DestTreePanel.__new__(DestTreePanel)

    def deferred_panel(self, opened, rerooted):
        panel = self.panel()
        panel._on_folder_activated = opened.append
        panel._on_folder_double_activated = rerooted.append
        panel._pending_click = None
        return panel

    def click(self, panel, row, n_press=1, gesture=None):
        if gesture is None:
            gesture = object()
        DestTreePanel._on_content_clicked(
            panel, gesture, n_press, 0.0, 0.0, FakeContent(row)
        )
        return gesture

    def stopped(self, panel, gesture):
        FolderTreePanel._on_gesture_stopped(panel, gesture)

    def cancelled(self, panel, gesture):
        FolderTreePanel._on_gesture_cancelled(panel, gesture, None)

    def activate(self, panel, row):
        panel.selection = FakeSelection(row)
        DestTreePanel._on_row_activate(panel, None, 0)

    def tree_row(self, info):
        store = Gio.ListStore.new(Gio.FileInfo)
        store.append(info)
        model = Gtk.TreeListModel.new(
            store, False, False, lambda _info: None
        )
        return model.get_item(0)

    def test_first_click_waits_for_the_double_click_window(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = FakeRow(info=file_info("Art", path=folder))

            gesture = self.click(panel, row)

            self.assertEqual(opened, [])
            self.assertEqual(rerooted, [])

            self.stopped(panel, gesture)

        self.assertEqual(opened, [folder])
        self.assertEqual(rerooted, [])
        self.assertFalse(row.expanded)
        self.assertEqual(row.set_calls, [])

    def test_double_click_reroots_without_moving(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = FakeRow(info=file_info("Art", path=folder))

            gesture = self.click(panel, row)
            self.click(panel, row, n_press=2, gesture=gesture)
            self.stopped(panel, gesture)

        self.assertEqual(opened, [])
        self.assertEqual(rerooted, [folder])

    def test_clicking_another_row_flushes_the_held_send_first(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder_a = Path(tmp) / "Art"
            folder_a.mkdir()
            folder_b = Path(tmp) / "Other"
            folder_b.mkdir()
            row_a = FakeRow(info=file_info("Art", path=folder_a))
            row_b = FakeRow(info=file_info("Other", path=folder_b))

            gesture_a = self.click(panel, row_a)
            gesture_b = self.click(panel, row_b)

            self.assertEqual(opened, [folder_a])

            self.stopped(panel, gesture_a)
            self.assertEqual(opened, [folder_a])

            self.stopped(panel, gesture_b)

        self.assertEqual(opened, [folder_a, folder_b])
        self.assertEqual(rerooted, [])

    def test_stopped_from_a_different_gesture_keeps_the_held_send(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = FakeRow(info=file_info("Art", path=folder))

            gesture = self.click(panel, row)

            self.stopped(panel, object())
            self.assertEqual(opened, [])

            self.stopped(panel, gesture)

        self.assertEqual(opened, [folder])
        self.assertEqual(rerooted, [])

    def test_cancel_drops_the_held_click_without_sending(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = FakeRow(info=file_info("Art", path=folder))

            gesture = self.click(panel, row)
            self.cancelled(panel, gesture)
            self.stopped(panel, gesture)

        self.assertEqual(opened, [])
        self.assertEqual(rerooted, [])
        self.assertIsNone(panel._pending_click)

    def test_cancel_from_another_gesture_keeps_the_held_click(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = FakeRow(info=file_info("Art", path=folder))

            gesture = self.click(panel, row)
            self.cancelled(panel, object())
            self.assertEqual(opened, [])

            self.stopped(panel, gesture)

        self.assertEqual(opened, [folder])
        self.assertEqual(rerooted, [])

    def test_double_clicking_another_row_flushes_then_reroots(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder_a = Path(tmp) / "Art"
            folder_a.mkdir()
            folder_b = Path(tmp) / "Other"
            folder_b.mkdir()
            row_a = FakeRow(info=file_info("Art", path=folder_a))
            row_b = self.tree_row(file_info("Other", path=folder_b))

            self.click(panel, row_a)
            gesture_b = self.click(panel, row_b)
            self.cancelled(panel, gesture_b)
            self.activate(panel, row_b)
            self.stopped(panel, gesture_b)

        self.assertEqual(opened, [folder_a])
        self.assertEqual(rerooted, [folder_b])
        self.assertIsNone(panel._pending_click)

    def test_row_activate_uses_the_double_click_policy(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = self.tree_row(file_info("Art", path=folder))
            panel._pending_click = (folder, object())

            self.activate(panel, row)

        self.assertEqual(opened, [])
        self.assertEqual(rerooted, [folder])
        self.assertIsNone(panel._pending_click)

    def test_row_activate_flushes_another_rows_held_click_first(self):
        opened = []
        rerooted = []
        panel = self.deferred_panel(opened, rerooted)

        with tempfile.TemporaryDirectory() as tmp:
            folder_a = Path(tmp) / "Art"
            folder_a.mkdir()
            folder_b = Path(tmp) / "Other"
            folder_b.mkdir()
            row_a = FakeRow(info=file_info("Art", path=folder_a))
            row_b = self.tree_row(file_info("Other", path=folder_b))

            self.click(panel, row_a)
            self.activate(panel, row_b)

        self.assertEqual(opened, [folder_a])
        self.assertEqual(rerooted, [folder_b])
        self.assertIsNone(panel._pending_click)

    def test_row_activate_without_a_double_policy_activates_the_row(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append
        panel._on_folder_double_activated = None
        panel._pending_click = None

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = self.tree_row(file_info("Art", path=folder))

            self.activate(panel, row)

        self.assertEqual(opened, [folder])

    def test_legacy_policy_sends_on_click_without_waiting(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append
        panel._on_folder_double_activated = None
        panel._pending_click = None

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Art"
            folder.mkdir()
            row = FakeRow(info=file_info("Art", path=folder))

            self.click(panel, row)
            self.click(panel, row, n_press=2)

        self.assertEqual(opened, [folder, folder])
        self.assertIsNone(panel._pending_click)

    def test_chevron_expansion_does_not_move_an_image(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append
        row = FakeRow(info=file_info("Art"))

        row.set_expanded(True)
        row.set_expanded(False)

        self.assertEqual(opened, [])

    def test_clicking_without_a_bound_row_is_harmless(self):
        panel = self.panel()
        opened = []
        panel._on_folder_activated = opened.append
        panel._on_folder_double_activated = lambda _path: None
        panel._pending_click = None

        gesture = self.click(panel, None)
        self.stopped(panel, gesture)

        self.assertEqual(opened, [])
        self.assertIsNone(panel._pending_click)

        held = Path("/tmp/held")
        panel._pending_click = (held, object())
        self.click(panel, None)

        self.assertEqual(opened, [held])
        self.assertIsNone(panel._pending_click)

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

    def test_dest_panel_connects_activate_for_the_double_click_policy(self):
        double_activated = lambda _path: None
        with mock.patch.object(
            FolderTreePanel, "__init__", return_value=None
        ) as init:
            panel = DestTreePanel.__new__(DestTreePanel)
            DestTreePanel.__init__(
                panel,
                on_folder_activated=lambda _path: None,
                on_folder_double_activated=double_activated,
            )

        self.assertTrue(init.call_args.kwargs["connect_activate"])
        self.assertIs(
            init.call_args.kwargs["on_folder_double_activated"],
            double_activated,
        )
        self.assertNotIn("first_release_only", init.call_args.kwargs)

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
