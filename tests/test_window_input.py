"""Pointer and keyboard focus-handling tests."""

from __future__ import annotations

from window_helpers import (
    Gdk,
    Gio,
    GLib,
    MainWindow,
    MoveRecord,
    PHASE_ERROR,
    PHASE_LOADING_MODEL,
    PHASE_MODEL_MISSING,
    PHASE_READY,
    SUGGESTION_LIMIT,
    Settings,
    SimpleNamespace,
    SuggestionMatch,
    SuggestionUpdate,
    Path,
    clip_dialog_module,
    clip_filters_module,
    destination_module,
    find_images,
    input_module,
    inspect,
    mock,
    resolve_path,
    sorting_module,
    suggestion_panel_module,
    tempfile,
    threading,
    unittest,
    window_module,
)

@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class FocusClickTests(unittest.TestCase):
    class FakeWidget:
        def __init__(self, parent=None):
            self.parent = parent

        def get_parent(self):
            return self.parent

    def test_widget_inside_itself_and_ancestors(self):
        ancestor = self.FakeWidget()
        child = self.FakeWidget(ancestor)
        grandchild = self.FakeWidget(child)

        self.assertTrue(
            MainWindow._widget_is_within(grandchild, ancestor)
        )
        self.assertTrue(MainWindow._widget_is_within(child, child))

    def test_widget_outside_is_not_inside(self):
        ancestor = self.FakeWidget()
        sibling = self.FakeWidget()

        self.assertFalse(MainWindow._widget_is_within(sibling, ancestor))
        self.assertFalse(MainWindow._widget_is_within(None, ancestor))


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class WindowPressedTests(unittest.TestCase):
    class Widget:
        def __init__(self, parent=None):
            self.parent = parent
            self.selected = ()
            self.selection = None

        def get_parent(self):
            return self.parent

        def get_selection_bounds(self):
            return self.selected

        def select_region(self, start, end):
            self.selection = (start, end)

    class Entry(Widget):
        pass

    class SearchEntry(Widget):
        pass

    class Text(Widget):
        pass

    def setUp(self):
        self.focus_calls = []
        self.window = MainWindow.__new__(MainWindow)
        self.window.set_focus = self.focus_calls.append
        self.fake_gtk = SimpleNamespace(
            Entry=self.Entry,
            SearchEntry=self.SearchEntry,
            Text=self.Text,
            PickFlags=SimpleNamespace(DEFAULT=0),
        )

    def press(self, focus, clicked):
        self.window.get_focus = lambda: focus
        self.window.pick = lambda _x, _y, _flags: clicked
        with mock.patch.object(input_module, "Gtk", self.fake_gtk):
            MainWindow._on_window_pressed(
                self.window, None, 1, 0.0, 0.0
            )

    def test_click_on_entry_padding_keeps_focus(self):
        entry = self.Entry()
        focus = self.Text(entry)

        self.press(focus, entry)

        self.assertEqual(self.focus_calls, [])

    def test_click_on_entry_icon_keeps_focus(self):
        entry = self.SearchEntry()
        focus = self.Text(entry)
        icon = self.Widget(entry)

        self.press(focus, icon)

        self.assertEqual(self.focus_calls, [])

    def test_click_outside_the_focused_entry_clears_focus(self):
        entry = self.Entry()
        focus = self.Text(entry)
        outside = self.Widget()

        self.press(focus, outside)

        self.assertEqual(self.focus_calls, [None])

    def test_click_outside_collapses_the_selection(self):
        entry = self.Entry()
        entry.selected = (1, 4)
        focus = self.Text(entry)
        outside = self.Widget()

        self.press(focus, outside)

        self.assertEqual(entry.selection, (4, 4))

    def test_click_on_another_entry_clears_focus(self):
        entry = self.Entry()
        focus = self.Text(entry)
        other = self.SearchEntry()
        other_text = self.Text(other)

        self.press(focus, other_text)

        self.assertEqual(self.focus_calls, [None])

    def test_click_on_breadcrumb_pencil_keeps_focus(self):
        class FakeBreadcrumb(self.Widget):
            pass

        bar = FakeBreadcrumb()
        entry = self.Entry(bar)
        focus = self.Text(entry)
        pencil = self.Widget(bar)

        with mock.patch.object(
            input_module, "BreadcrumbBar", FakeBreadcrumb
        ):
            self.press(focus, pencil)

        self.assertEqual(self.focus_calls, [])

    def test_non_text_focus_is_ignored(self):
        self.window.get_focus = lambda: self.Widget()
        self.window.pick = lambda *args: self.fail("pick must not run")
        with mock.patch.object(input_module, "Gtk", self.fake_gtk):
            MainWindow._on_window_pressed(
                self.window, None, 1, 0.0, 0.0
            )

        self.assertEqual(self.focus_calls, [])


if __name__ == "__main__":
    unittest.main()
