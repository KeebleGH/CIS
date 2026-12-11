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
    from fanartsort.source_tree import (
        FolderTreePanel,
        _REVEAL_MAX_ATTEMPTS,
    )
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
    def __init__(
        self,
        *,
        expanded=False,
        info=None,
        children=None,
        expandable=False,
    ):
        self.expanded = expanded
        self.info = info
        self.children = children
        self.expandable = expandable
        self.set_calls = []
        self.requested = []
        self.child_rows = []

    def get_item(self):
        return self.info

    def get_expanded(self):
        return self.expanded

    def set_expanded(self, value):
        self.expanded = value
        self.set_calls.append(value)

    def is_expandable(self):
        return self.expandable

    def get_children(self):
        return self.children

    def get_child_row(self, position):
        self.requested.append(position)
        return self.child_rows[position]


class FakeModel:
    def __init__(self, items):
        self.items = list(items)

    def get_n_items(self):
        return len(self.items)

    def get_item(self, position):
        return self.items[position]


class FakeRootList:
    def __init__(self, loading=False):
        self.loading = loading

    def is_loading(self):
        return self.loading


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


@unittest.skipIf(DestTreePanel is None, "GTK is not available")
class DestTreeExpansionTests(unittest.TestCase):
    def panel(self):
        panel = DestTreePanel.__new__(DestTreePanel)
        panel._restore_token = 0
        panel._restore_paths = []
        panel.root_list = None
        panel.tree_model = None
        return panel

    def reroot_panel(self):
        panel = self.panel()
        panel._root = None
        panel._excluded = None
        panel._built = False
        panel.selection = FakeSelection()
        return panel

    def test_collect_expanded_paths_walks_expanded_descendants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            sub = art / "Sub"
            other = root / "Other"
            child = FakeRow(
                expanded=True, info=file_info("Sub", path=sub)
            )
            expanded = FakeRow(
                expanded=True,
                info=file_info("Art", path=art),
                children=FakeModel([child]),
            )
            collapsed = FakeRow(info=file_info("Other", path=other))
            panel = self.panel()
            panel.tree_model = FakeModel(
                [object(), collapsed, expanded]
            )

            self.assertEqual(
                panel.collect_expanded_paths(), [art, sub]
            )

    def test_collect_expanded_paths_without_a_model_is_empty(self):
        self.assertEqual(self.panel().collect_expanded_paths(), [])

    def test_restore_step_expands_the_recorded_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "Art"
            row = FakeRow(
                info=file_info("Art", path=art), expandable=True
            )
            panel = self.panel()
            panel._restore_token = 3
            panel._restore_paths = [art]
            panel.tree_model = FakeModel([row])
            panel.root_list = FakeRootList()

            panel._restore_step(3, art, ("Art",), 0, 0, [])

        self.assertTrue(row.expanded)
        self.assertEqual(row.set_calls, [True])
        self.assertEqual(panel._restore_paths, [])

    def test_restore_step_binds_depth_zero_by_path_not_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested_art = root / "Alpha" / "Art"
            top_level_art = root / "Art"
            nested = FakeRow(
                info=file_info("Art", path=nested_art),
                expandable=True,
            )
            top_level = FakeRow(
                info=file_info("Art", path=top_level_art),
                expandable=True,
            )
            panel = self.panel()
            panel._restore_token = 3
            panel._restore_paths = [top_level_art]
            panel.tree_model = FakeModel([nested, top_level])
            panel.root_list = FakeRootList()

            panel._restore_step(
                3, top_level_art, ("Art",), 0, 0, []
            )

        self.assertEqual(nested.set_calls, [])
        self.assertFalse(nested.expanded)
        self.assertEqual(top_level.set_calls, [True])
        self.assertTrue(top_level.expanded)
        self.assertEqual(panel._restore_paths, [])

    def test_restore_step_expands_each_level_after_children_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            sub = art / "Sub"
            child = FakeRow(
                info=file_info("Sub", path=sub), expandable=True
            )
            parent = FakeRow(
                info=file_info("Art", path=art),
                expandable=True,
                children=FakeModel([child]),
            )
            parent.child_rows = [child]
            panel = self.panel()
            panel._restore_token = 3
            panel._restore_paths = [sub]
            panel.tree_model = FakeModel([parent])
            panel.root_list = FakeRootList()
            scheduled = []

            def timeout_add(_ms, callback, *args):
                scheduled.append((callback, args))
                return 1

            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add",
                side_effect=timeout_add,
            ):
                panel._restore_step(3, sub, ("Art", "Sub"), 0, 0, [])
                self.assertTrue(parent.expanded)
                self.assertEqual(len(scheduled), 1)
                callback, args = scheduled[0]
                callback(*args)

        self.assertEqual(parent.set_calls, [True])
        self.assertTrue(child.expanded)
        self.assertEqual(child.set_calls, [True])
        self.assertEqual(panel._restore_paths, [])

    def test_restore_step_retries_while_children_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            sub = art / "Sub"
            child = FakeRow(
                info=file_info("Sub", path=sub), expandable=True
            )
            parent = FakeRow(
                expanded=True,
                info=file_info("Art", path=art),
                expandable=True,
            )
            parent.child_rows = [child]
            panel = self.panel()
            panel._restore_token = 3
            panel._restore_paths = [sub]
            panel.tree_model = FakeModel([parent])
            scheduled = []

            def timeout_add(ms, callback, *args):
                scheduled.append((ms, callback, args))
                return 1

            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add",
                side_effect=timeout_add,
            ):
                panel._restore_step(
                    3, sub, ("Art", "Sub"), 1, 0, [parent]
                )

                self.assertEqual(len(scheduled), 1)
                ms, callback, args = scheduled[0]
                self.assertGreater(ms, 0)
                self.assertEqual(args[3], 1)
                self.assertEqual(args[4], 1)
                self.assertEqual(panel._restore_paths, [sub])

                parent.children = FakeModel([child])
                callback(*args)

        self.assertTrue(child.expanded)
        self.assertEqual(panel._restore_paths, [])

    def test_restore_step_ignores_a_stale_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "Art"
            row = FakeRow(
                info=file_info("Art", path=art), expandable=True
            )
            panel = self.panel()
            panel._restore_token = 4
            panel._restore_paths = [art]
            panel.tree_model = FakeModel([row])
            panel.root_list = FakeRootList()

            panel._restore_step(3, art, ("Art",), 0, 0, [])

        self.assertFalse(row.expanded)
        self.assertEqual(row.set_calls, [])
        self.assertEqual(panel._restore_paths, [art])

    def test_second_restore_cancels_a_scheduled_walk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            other = root / "Other"
            art_row = FakeRow(
                info=file_info("Art", path=art), expandable=True
            )
            other_row = FakeRow(
                info=file_info("Other", path=other), expandable=True
            )
            panel = self.panel()
            panel.tree_model = FakeModel([art_row, other_row])
            panel.root_list = FakeRootList()
            scheduled = []

            def timeout_add(_ms, callback, *args):
                scheduled.append((callback, args))
                return len(scheduled)

            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add",
                side_effect=timeout_add,
            ):
                panel.restore_expanded_paths([art], root)
                self.assertEqual(len(scheduled), 1)
                first_callback, first_args = scheduled[0]

                panel.restore_expanded_paths([other], root)
                self.assertEqual(len(scheduled), 2)
                self.assertEqual(panel._restore_paths, [other])

                first_callback(*first_args)
                self.assertFalse(art_row.expanded)
                self.assertEqual(panel._restore_paths, [other])

                second_callback, second_args = scheduled[1]
                second_callback(*second_args)

        self.assertTrue(other_row.expanded)
        self.assertEqual(panel._restore_paths, [])

    def test_restore_step_gives_up_after_max_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            sub = art / "Sub"
            parent = FakeRow(
                expanded=True,
                info=file_info("Art", path=art),
                expandable=True,
            )
            panel = self.panel()
            panel._restore_token = 3
            panel._restore_paths = [sub]
            panel.tree_model = FakeModel([parent])

            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ) as timeout_add:
                panel._restore_step(
                    3,
                    sub,
                    ("Art", "Sub"),
                    1,
                    _REVEAL_MAX_ATTEMPTS,
                    [parent],
                )

        timeout_add.assert_not_called()
        self.assertEqual(panel._restore_paths, [])

    def test_restore_expanded_paths_keeps_only_paths_below_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            sub = art / "Sub"
            sibling = root / "Other"
            panel = self.panel()
            panel.tree_model = FakeModel([])

            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ) as timeout_add:
                panel.restore_expanded_paths(
                    [art, sub, sibling], art
                )

        self.assertEqual(panel._restore_paths, [sub])
        self.assertEqual(timeout_add.call_count, 1)

    def test_rerooting_keeps_only_expanded_paths_below_the_new_root(self):
        panel = self.reroot_panel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            sub = art / "Sub"
            sibling = root / "Other"
            sub.mkdir(parents=True)

            panel.collect_expanded_paths = mock.Mock(
                return_value=[sub, sibling]
            )
            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ) as timeout_add:
                DestTreePanel.set_root(panel, art, None)

        panel.collect_expanded_paths.assert_called_once_with()
        self.assertEqual(panel._root, art)
        self.assertEqual(panel._restore_paths, [sub])
        self.assertEqual(timeout_add.call_count, 1)

    def test_rerooting_never_restores_the_excluded_folder(self):
        panel = self.reroot_panel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            excluded = root / "Unsorted"
            excluded.mkdir()

            panel.collect_expanded_paths = mock.Mock(
                return_value=[excluded]
            )
            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ) as timeout_add:
                DestTreePanel.set_root(panel, root, excluded)

        self.assertEqual(panel._restore_paths, [])
        timeout_add.assert_not_called()

    def test_rerooting_skips_paths_inside_the_excluded_folder(self):
        panel = self.reroot_panel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            excluded = root / "Unsorted"
            inner = excluded / "Inner"
            inner.mkdir(parents=True)

            panel.collect_expanded_paths = mock.Mock(
                return_value=[inner]
            )
            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ) as timeout_add:
                DestTreePanel.set_root(panel, root, excluded)

        self.assertEqual(panel._restore_paths, [])
        timeout_add.assert_not_called()

    def test_rerooting_merges_restores_still_in_flight(self):
        panel = self.reroot_panel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "Art"
            sub = art / "Sub"
            panel._restore_token = 0
            panel.tree_model = FakeModel(
                [
                    FakeRow(
                        expanded=True,
                        info=file_info("Art", path=art),
                    )
                ]
            )
            panel.root_list = FakeRootList()
            panel.selection = FakeSelection()

            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ) as timeout_add:
                panel.restore_expanded_paths([sub], root)
                self.assertEqual(panel._restore_paths, [sub])
                self.assertEqual(timeout_add.call_count, 1)

                DestTreePanel.set_root(panel, art, None)

        self.assertEqual(panel._restore_paths, [sub])
        self.assertGreater(timeout_add.call_count, 1)

    def test_setting_no_root_clears_restore_state(self):
        panel = self.reroot_panel()
        panel._restore_paths = [Path("/tmp/Art")]
        panel._restore_token = 7
        panel.tree_model = FakeModel([])

        DestTreePanel.set_root(panel, None, None)

        self.assertEqual(panel._restore_paths, [])
        self.assertGreater(panel._restore_token, 7)
        self.assertIsNone(panel.tree_model)
        self.assertIsNone(panel.selection.model)

    def test_unchanged_root_skips_expansion_collection(self):
        panel = self.reroot_panel()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel.collect_expanded_paths = mock.Mock(return_value=[])
            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ):
                DestTreePanel.set_root(panel, root, None)

            built = panel.tree_model
            panel.collect_expanded_paths.reset_mock()
            with mock.patch(
                "fanartsort.source_tree.GLib.timeout_add"
            ) as timeout_add:
                DestTreePanel.set_root(panel, root, None)

        panel.collect_expanded_paths.assert_not_called()
        timeout_add.assert_not_called()
        self.assertIs(panel.tree_model, built)


if __name__ == "__main__":
    unittest.main()
