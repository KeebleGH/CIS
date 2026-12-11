"""Keyboard and pointer handling for the main window."""

from __future__ import annotations


import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Gdk, Gtk

from ..breadcrumb import BreadcrumbBar
from ..suggestions import SUGGESTION_LIMIT

class _InputMixin:
    """Keyboard and pointer handling for the main window."""

    def _on_window_pressed(
        self,
        _gesture: Gtk.GestureClick,
        _n_press: int,
        x: float,
        y: float,
    ) -> None:
        """Clear a text field's selection when clicking outside of it."""

        container = self._text_focus_container(self.get_focus())
        if container is None:
            return

        clicked = self.pick(x, y, Gtk.PickFlags.DEFAULT)
        if self._widget_is_within(clicked, container):
            return

        # Clicking the pencil of the bar being edited moves focus within
        # the bar; keep the entry focused so its typed text survives.
        breadcrumb = self._breadcrumb_ancestor(container)
        if (
            breadcrumb is not None
            and self._widget_is_within(clicked, breadcrumb)
        ):
            return

        self.set_focus(None)
        self._clear_text_selection(container)

    @staticmethod
    def _clear_text_selection(container) -> None:
        """Collapse selected text in the widget that just lost focus."""

        bounds = container.get_selection_bounds()
        if bounds:
            _start, end = bounds
            container.select_region(end, end)

    @staticmethod
    def _text_focus_container(focus):
        """Return the widget that counts as the focused text area.

        Gtk.Entry and Gtk.SearchEntry keep their editable text in an internal
        Gtk.Text child, and that child is what Gtk.Window.get_focus() returns.
        Using it directly would make clicks on the entry's padding or icons
        look like outside clicks, so treat the whole entry as the focus area.
        """

        if not isinstance(focus, (Gtk.Entry, Gtk.SearchEntry, Gtk.Text)):
            return None
        if isinstance(focus, Gtk.Text):
            parent = focus.get_parent()
            if isinstance(parent, (Gtk.Entry, Gtk.SearchEntry)):
                return parent
        return focus

    @staticmethod
    def _widget_is_within(widget, ancestor) -> bool:
        while widget is not None:
            if widget is ancestor:
                return True
            widget = widget.get_parent()
        return False

    @staticmethod
    def _breadcrumb_ancestor(widget) -> BreadcrumbBar | None:
        while widget is not None:
            if isinstance(widget, BreadcrumbBar):
                return widget
            widget = widget.get_parent()
        return None

    def _on_key_pressed(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        _keycode: int,
        state: Gdk.ModifierType,
    ) -> bool:
        if state & Gdk.ModifierType.CONTROL_MASK and keyval in (
            Gdk.KEY_o,
            Gdk.KEY_O,
        ):
            self.choose_folder()
            return True
        if state & Gdk.ModifierType.CONTROL_MASK and keyval in (
            Gdk.KEY_r,
            Gdk.KEY_R,
        ):
            self.refresh_files()
            return True
        focus = self.get_focus()
        text_focus = isinstance(
            focus, (Gtk.Entry, Gtk.SearchEntry, Gtk.Text)
        )
        if text_focus and (
            self._text_focus_container(focus)
            is not self.dest_breadcrumb.entry
        ):
            return False

        if state & Gdk.ModifierType.CONTROL_MASK and keyval in (
            Gdk.KEY_l,
            Gdk.KEY_L,
        ):
            if not self.sidebar.get_visible():
                return False
            self.dest_breadcrumb.begin_edit()
            return True

        if text_focus:
            return False

        if state & Gdk.ModifierType.CONTROL_MASK and keyval in (
            Gdk.KEY_z,
            Gdk.KEY_Z,
        ):
            if self._undo_stack:
                self.undo_last()
                return True
            return False

        if self.stack.get_visible_child_name() != "viewer":
            return False

        if keyval in (Gdk.KEY_s, Gdk.KEY_S):
            self.skip()
            return True
        if not (
            state
            & (
                Gdk.ModifierType.CONTROL_MASK
                | Gdk.ModifierType.ALT_MASK
                | Gdk.ModifierType.SUPER_MASK
            )
        ):
            if Gdk.KEY_1 <= keyval <= Gdk.KEY_1 + SUGGESTION_LIMIT - 1:
                return self._move_to_suggestion(keyval - Gdk.KEY_1)
        if keyval == Gdk.KEY_Left:
            self.go(-1)
            return True
        if keyval == Gdk.KEY_Right:
            self.go(1)
            return True
        return False
