"""Headless tests for the breadcrumb path helpers.

The widget itself needs a display, but the path splitting and overflow math
are plain functions that can be exercised anywhere.
"""

import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import gi

    gi.require_version("Gtk", "4.0")

    from fanartsort.breadcrumb import (
        BreadcrumbBar,
        collapsed_leading_count,
        split_path,
    )
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    BreadcrumbBar = None  # type: ignore[assignment]
    collapsed_leading_count = None  # type: ignore[assignment]
    split_path = None  # type: ignore[assignment]


@unittest.skipIf(BreadcrumbBar is None, "GTK is not available")
class SplitPathTests(unittest.TestCase):
    def test_splits_an_absolute_path_into_root_and_names(self):
        segments = split_path("/home/keeble/Pictures/haikyuu/karasuno")

        self.assertEqual(
            [segment.label for segment in segments],
            ["/", "home", "keeble", "Pictures", "haikyuu", "karasuno"],
        )
        self.assertEqual(
            [segment.path for segment in segments],
            [
                Path("/"),
                Path("/home"),
                Path("/home/keeble"),
                Path("/home/keeble/Pictures"),
                Path("/home/keeble/Pictures/haikyuu"),
                Path("/home/keeble/Pictures/haikyuu/karasuno"),
            ],
        )

    def test_the_filesystem_root_is_one_segment(self):
        segments = split_path("/")

        self.assertEqual([segment.label for segment in segments], ["/"])
        self.assertEqual([segment.path for segment in segments], [Path("/")])

    def test_accepts_a_path_object_and_keeps_its_parts(self):
        path = Path("/tmp/Art") / "Chapter 1"

        segments = split_path(path)

        self.assertEqual(
            [segment.label for segment in segments],
            ["/", "tmp", "Art", "Chapter 1"],
        )
        self.assertEqual(segments[-1].path, path)

    def test_expands_home_into_an_absolute_path(self):
        home = Path.home()

        segments = split_path("~/Pictures/Art")

        self.assertEqual(segments[-1].path, home / "Pictures" / "Art")
        self.assertEqual(segments[-1].label, "Art")
        self.assertTrue(
            all(segment.path.is_absolute() for segment in segments)
        )

    def test_relative_input_is_made_absolute(self):
        relative = Path("Art") / "Unsorted"

        segments = split_path(relative)

        self.assertEqual(
            segments[-1].path, Path.cwd() / relative
        )
        self.assertEqual(segments[-1].label, "Unsorted")
        self.assertTrue(
            all(segment.path.is_absolute() for segment in segments)
        )


class FakeEntry:
    def __init__(self, text=""):
        self.text = text
        self.position = None
        self.classes = set()
        self.focus_count = 0
        self.before_grab = None
        self.selection = None

    def set_text(self, text):
        self.text = text

    def set_position(self, position):
        self.position = position

    def remove_css_class(self, name):
        self.classes.discard(name)

    def grab_focus(self):
        self.focus_count += 1
        if self.before_grab is not None:
            self.before_grab()

    def select_region(self, start, end):
        self.selection = (start, end)


class FakeStack:
    def __init__(self, name):
        self.name = name

    def get_visible_child_name(self):
        return self.name

    def set_visible_child_name(self, name):
        self.name = name


@unittest.skipIf(BreadcrumbBar is None, "GTK is not available")
class BeginEditTests(unittest.TestCase):
    def test_already_editing_preserves_typed_text(self):
        entry = FakeEntry("typed but not submitted")
        stack = FakeStack("edit")
        bar = SimpleNamespace(entry=entry, _stack=stack)

        BreadcrumbBar.begin_edit(bar)

        self.assertEqual(entry.text, "typed but not submitted")
        self.assertEqual(entry.focus_count, 1)
        self.assertIsNone(entry.position)
        self.assertIsNone(entry.selection)

    def test_entering_edit_loads_the_path_and_selects_it(self):
        entry = FakeEntry("")
        stack = FakeStack("crumbs")
        bar = SimpleNamespace(
            entry=entry, _stack=stack, _path=Path("/tmp/Art")
        )

        BreadcrumbBar.begin_edit(bar)

        self.assertEqual(entry.text, "/tmp/Art")
        self.assertEqual(entry.position, -1)
        self.assertEqual(entry.selection, (0, -1))
        self.assertEqual(entry.focus_count, 1)
        self.assertEqual(stack.name, "edit")

    def test_entering_edit_resets_the_focus_guard_before_focusing(self):
        entry = FakeEntry("")
        stack = FakeStack("crumbs")
        bar = SimpleNamespace(
            entry=entry,
            _stack=stack,
            _path=Path("/tmp/Art"),
            _edit_focus_held=True,
        )
        held_at_focus = []
        entry.before_grab = lambda: held_at_focus.append(
            bar._edit_focus_held
        )

        BreadcrumbBar.begin_edit(bar)

        self.assertEqual(held_at_focus, [False])
        self.assertFalse(bar._edit_focus_held)

    def test_cancel_edit_restores_the_shown_path_and_crumbs(self):
        entry = FakeEntry("/typed/but/not/submitted")
        stack = FakeStack("edit")
        bar = SimpleNamespace(
            entry=entry,
            _stack=stack,
            _path=Path("/tmp/Art"),
            _show_crumbs=lambda: stack.set_visible_child_name(
                "crumbs"
            ),
            _schedule_relayout=lambda: None,
        )

        BreadcrumbBar.cancel_edit(bar)

        self.assertEqual(entry.text, "/tmp/Art")
        self.assertEqual(entry.position, -1)
        self.assertEqual(stack.name, "crumbs")


@unittest.skipIf(BreadcrumbBar is None, "GTK is not available")
class EditFocusTests(unittest.TestCase):
    def test_focus_loss_while_editing_reverts_to_crumbs(self):
        cancelled = []
        bar = SimpleNamespace(
            _stack=FakeStack("edit"),
            _edit_focus_held=True,
            cancel_edit=lambda: cancelled.append(True),
        )

        BreadcrumbBar._on_entry_focus_leave(bar, None)

        self.assertEqual(cancelled, [True])
        self.assertFalse(bar._edit_focus_held)

    def test_focus_loss_after_submit_does_not_revert(self):
        cancelled = []
        bar = SimpleNamespace(
            _stack=FakeStack("crumbs"),
            _edit_focus_held=True,
            cancel_edit=lambda: cancelled.append(True),
        )

        BreadcrumbBar._on_entry_focus_leave(bar, None)

        self.assertEqual(cancelled, [])
        self.assertFalse(bar._edit_focus_held)

    def test_focus_gain_marks_the_edit_active(self):
        cancelled = []
        bar = SimpleNamespace(
            _stack=FakeStack("edit"),
            _edit_focus_held=False,
            cancel_edit=lambda: cancelled.append(True),
        )

        BreadcrumbBar._on_entry_focus_enter(bar, None)

        self.assertEqual(cancelled, [])
        self.assertTrue(bar._edit_focus_held)

    def test_initial_leave_notification_is_ignored(self):
        cancelled = []
        bar = SimpleNamespace(
            _stack=FakeStack("edit"),
            _edit_focus_held=False,
            cancel_edit=lambda: cancelled.append(True),
        )

        BreadcrumbBar._on_entry_focus_leave(bar, None)

        self.assertEqual(cancelled, [])
        self.assertFalse(bar._edit_focus_held)


@unittest.skipIf(BreadcrumbBar is None, "GTK is not available")
class ErrorStateTests(unittest.TestCase):
    def test_showing_crumbs_clears_the_edit_error(self):
        entry = FakeEntry()
        entry.classes.add("error")
        stack = FakeStack("edit")
        bar = SimpleNamespace(entry=entry, _stack=stack)
        bar.clear_error = lambda: BreadcrumbBar.clear_error(bar)

        BreadcrumbBar._show_crumbs(bar)

        self.assertNotIn("error", entry.classes)
        self.assertEqual(stack.name, "crumbs")


@unittest.skipIf(BreadcrumbBar is None, "GTK is not available")
class MenuActivationTests(unittest.TestCase):
    def test_menu_activation_routes_the_path_to_the_callback(self):
        activated = []
        bar = SimpleNamespace(_on_crumb_activated=activated.append)
        parameter = SimpleNamespace(
            get_string=lambda: "/tmp/Art"
        )

        BreadcrumbBar._on_menu_activate(bar, None, parameter)

        self.assertEqual(activated, [Path("/tmp/Art")])

    def test_malformed_menu_parameters_are_ignored(self):
        for parameter in (
            None,
            SimpleNamespace(get_string=lambda: object()),
        ):
            with self.subTest(parameter=parameter):
                activated = []
                bar = SimpleNamespace(
                    _on_crumb_activated=activated.append
                )

                BreadcrumbBar._on_menu_activate(
                    bar, None, parameter
                )

                self.assertEqual(activated, [])


@unittest.skipIf(BreadcrumbBar is None, "GTK is not available")
class LayoutCacheTests(unittest.TestCase):
    def test_unmap_invalidates_cached_measurements(self):
        bar = SimpleNamespace(
            _tick_id=0,
            _last_width=300,
            _widths=[40.0, 60.0],
            _ellipsis_width=20.0,
        )

        BreadcrumbBar._on_unmap(bar, None)

        self.assertEqual(bar._last_width, -1)
        self.assertEqual(bar._widths, [])
        self.assertEqual(bar._ellipsis_width, 0.0)


@unittest.skipIf(BreadcrumbBar is None, "GTK is not available")
class CollapseTests(unittest.TestCase):
    def count(self, widths, available, *, ellipsis=20):
        return collapsed_leading_count(widths, available, ellipsis)

    def test_everything_fits_when_there_is_enough_room(self):
        self.assertEqual(self.count([40, 40, 40], 200), 0)
        self.assertEqual(self.count([40, 40, 40], 120), 0)

    def test_hides_leading_segments_until_the_rest_fits(self):
        widths = [40, 40, 40, 40]

        self.assertEqual(self.count(widths, 150), 1)
        self.assertEqual(self.count(widths, 120), 2)
        self.assertEqual(self.count(widths, 70), 3)
        self.assertEqual(self.count(widths, 50), 3)

    def test_always_keeps_the_last_segment(self):
        self.assertEqual(self.count([80, 80, 80], 10), 2)
        self.assertEqual(self.count([100], 10), 0)
        self.assertEqual(self.count([], 10), 0)

    def test_a_wide_ellipsis_accounts_for_its_own_width(self):
        widths = [40, 40, 40]

        self.assertEqual(
            self.count(widths, 110, ellipsis=25), 1
        )
        self.assertEqual(
            self.count(widths, 100, ellipsis=25), 2
        )
