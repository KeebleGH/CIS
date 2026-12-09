"""Clickable path breadcrumbs shared by the source and destination bars.

``split_path()`` and ``collapsed_leading_count()`` are pure helpers so the
path rendering and overflow math can be tested without a display.  The
``BreadcrumbBar`` widget glues them to GTK: each segment is a flat button,
leading segments collapse into a ``...`` menu when space is tight, and a
pencil button swaps the crumbs for a text entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

from gi.repository import Gdk, Gio, GLib, Gtk, Pango


@dataclass(frozen=True)
class PathSegment:
    """One clickable piece of a path."""

    label: str
    path: Path


def split_path(path: str | Path) -> list[PathSegment]:
    """Split *path* into the labels and absolute paths shown in a bar.

    The filesystem root is its own segment with the label ``/``.  Relative
    input is made absolute first; ``~`` is expanded.  The result is not
    resolved, so symlinks and ``..`` stay visible exactly as passed in.
    """

    path = Path(path).expanduser()
    if not path.is_absolute():
        path = path.absolute()

    parts = path.parts
    if not parts:
        return [PathSegment("/", Path("/"))]

    root = Path(parts[0])
    segments = [PathSegment(str(root) or "/", root)]
    current = root
    for part in parts[1:]:
        current = current / part
        segments.append(PathSegment(part, current))
    return segments


def collapsed_leading_count(
    widths: Sequence[float],
    available_width: float,
    ellipsis_width: float,
) -> int:
    """Return how many leading segments must collapse to fit.

    *widths* are the display widths in order, each including the separator
    that follows it.  When the leading segments are hidden, a ``...``
    button of *ellipsis_width* (also including its following separator)
    takes their place.  The last segment is always kept, even when it alone
    is wider than the bar.
    """

    count = len(widths)
    if count < 2:
        return 0

    if sum(widths) <= available_width:
        return 0

    for hidden in range(1, count):
        width = ellipsis_width + sum(widths[hidden:])
        if width <= available_width:
            return hidden

    return count - 1


class BreadcrumbBar(Gtk.Box):
    """Path bar with clickable crumbs, overflow menu, and edit mode."""

    def __init__(
        self,
        *,
        on_crumb_activated: Callable[[Path], bool | None],
        on_submit: Callable[[], bool],
        placeholder: str = "",
        edit_tooltip: str = "Edit path",
        tooltip: str | None = None,
    ) -> None:
        super().__init__(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=4
        )
        self._on_crumb_activated = on_crumb_activated
        self._on_submit = on_submit
        self._placeholder = placeholder
        self._path: Path | None = None
        self._segments: list[PathSegment] = []
        self._buttons: list[Gtk.Button] = []
        self._separators: list[Gtk.Label | None] = []
        self._hidden_count = -1
        self._relayout_source = 0
        self._last_width = -1
        self._tick_id = 0
        self._widths: list[float] = []
        self._ellipsis_width = 0.0
        self._edit_focus_held = False

        self.set_hexpand(True)
        self.connect("map", self._on_map)
        self.connect("unmap", self._on_unmap)
        if tooltip is not None:
            self.set_tooltip_text(tooltip)

        self._crumbs_box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=0
        )
        self._crumbs_box.set_hexpand(True)
        self._crumbs_box.set_valign(Gtk.Align.CENTER)
        self._crumbs_box.set_overflow(Gtk.Overflow.HIDDEN)

        self._ellipsis = Gtk.MenuButton()
        self._ellipsis.set_child(Gtk.Label(label="..."))
        self._ellipsis.add_css_class("flat")
        self._ellipsis.add_css_class("crumb")
        self._ellipsis.set_tooltip_text("Show hidden parent folders")
        self._set_accessible_label(
            self._ellipsis, "Show hidden parent folders"
        )
        self._menu = Gio.Menu()
        self._menu_action_group = Gio.SimpleActionGroup()
        action = Gio.SimpleAction.new(
            "activate", GLib.VariantType.new("s")
        )
        action.connect("activate", self._on_menu_activate)
        self._menu_action_group.add_action(action)
        popover = Gtk.PopoverMenu.new_from_model(self._menu)
        popover.insert_action_group(
            "breadcrumb", self._menu_action_group
        )
        self._ellipsis.set_popover(popover)
        self._ellipsis_separator = self._make_separator()

        self._stack = Gtk.Stack()
        self._stack.set_hexpand(True)
        self._stack.set_valign(Gtk.Align.CENTER)
        self._stack.set_hhomogeneous(False)
        self._stack.set_vhomogeneous(False)
        self._stack.add_named(self._crumbs_box, "crumbs")

        self.entry = Gtk.Entry()
        self.entry.set_hexpand(True)
        self.entry.set_width_chars(6)
        self.entry.set_placeholder_text(placeholder)
        if tooltip is not None:
            self.entry.set_tooltip_text(tooltip)
        self.entry.connect("activate", self._on_entry_activate)
        # Gtk.Entry keeps focus on an internal Gtk.Text child, so track
        # focus with a controller instead of the entry's has-focus property.
        focus_controller = Gtk.EventControllerFocus()
        focus_controller.connect(
            "enter", self._on_entry_focus_enter
        )
        focus_controller.connect(
            "leave", self._on_entry_focus_leave
        )
        self.entry.add_controller(focus_controller)
        key_controller = Gtk.EventControllerKey()
        key_controller.connect(
            "key-pressed", self._on_entry_key_pressed
        )
        self.entry.add_controller(key_controller)
        self._stack.add_named(self.entry, "edit")
        self._stack.set_visible_child_name("crumbs")
        self.append(self._stack)

        self._edit_button = Gtk.Button(
            icon_name="document-edit-symbolic"
        )
        self._edit_button.add_css_class("flat")
        self._edit_button.set_valign(Gtk.Align.CENTER)
        self._edit_button.set_focus_on_click(False)
        self._edit_button.set_tooltip_text(edit_tooltip)
        self._set_accessible_label(self._edit_button, edit_tooltip)
        self._edit_button.connect("clicked", self._on_edit_clicked)
        self.append(self._edit_button)

        self._show_placeholder()

    # -- Public API -------------------------------------------------------

    def set_path(self, path: Path | str | None) -> None:
        """Show *path* as crumbs, or the placeholder when it is ``None``."""

        self._path = None if path is None else Path(path)
        if self._path is None:
            self._segments = []
            self.entry.set_text("")
        else:
            self._segments = split_path(self._path)
            self.entry.set_text(str(self._path))
        self.entry.set_position(-1)
        self._rebuild_crumbs()
        self._show_crumbs()
        self._schedule_relayout()

    def clear_error(self) -> None:
        """Remove the error highlight from the edit entry."""

        self.entry.remove_css_class("error")

    def begin_edit(self) -> None:
        """Switch to the text entry and focus it.

        When the bar is already editing, only refocus the entry so text that
        has already been typed is preserved.
        """

        if self._stack.get_visible_child_name() == "edit":
            self.entry.grab_focus()
            return
        self._edit_focus_held = False
        text = "" if self._path is None else str(self._path)
        self.entry.set_text(text)
        self.entry.set_position(-1)
        self.entry.remove_css_class("error")
        self._stack.set_visible_child_name("edit")
        self.entry.grab_focus()
        self.entry.select_region(0, -1)

    def cancel_edit(self) -> None:
        """Leave edit mode without submitting the typed text."""

        text = "" if self._path is None else str(self._path)
        self.entry.set_text(text)
        self.entry.set_position(-1)
        self._show_crumbs()
        self._schedule_relayout()

    # -- Crumb construction ----------------------------------------------

    def _make_separator(self) -> Gtk.Label:
        separator = Gtk.Label(label="/")
        separator.add_css_class("dim-label")
        separator.add_css_class("breadcrumb-separator")
        return separator

    def _rebuild_crumbs(self) -> None:
        child = self._crumbs_box.get_first_child()
        while child is not None:
            self._crumbs_box.remove(child)
            child = self._crumbs_box.get_first_child()

        self._buttons = []
        self._separators = []
        self._hidden_count = -1
        self._last_width = -1
        self._widths = []
        self._ellipsis_width = 0.0

        if self._path is None:
            self._show_placeholder()
            return

        self._crumbs_box.append(self._ellipsis)
        self._crumbs_box.append(self._ellipsis_separator)
        last_index = len(self._segments) - 1
        for index, segment in enumerate(self._segments):
            button = Gtk.Button()
            button.add_css_class("flat")
            button.add_css_class("crumb")
            button.set_tooltip_text(str(segment.path))
            label = Gtk.Label(label=segment.label)
            label.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
            label.set_max_width_chars(30)
            button.set_child(label)
            button.connect(
                "clicked", self._on_crumb_clicked, segment.path
            )
            self._crumbs_box.append(button)
            self._buttons.append(button)
            # The root segment already displays "/", so it does not get a
            # separator of its own.
            separator = None
            if 0 < index < last_index:
                separator = self._make_separator()
                self._crumbs_box.append(separator)
            self._separators.append(separator)

        self._ellipsis.set_visible(False)
        self._ellipsis_separator.set_visible(False)

    def _show_placeholder(self) -> None:
        label = Gtk.Label(label=self._placeholder, xalign=0.0)
        label.add_css_class("dim-label")
        label.set_hexpand(True)
        label.set_ellipsize(Pango.EllipsizeMode.END)
        self._crumbs_box.append(label)

    # -- Overflow ---------------------------------------------------------

    def _schedule_relayout(self) -> None:
        if self._relayout_source:
            return
        self._relayout_source = GLib.idle_add(self._relayout_idle)

    def _relayout_idle(self) -> bool:
        self._relayout_source = 0
        if self._stack.get_visible_child_name() == "crumbs":
            width = self._crumbs_box.get_width()
            if width > 0:
                self._relayout(width)
        return GLib.SOURCE_REMOVE

    def _relayout(self, available_width: float) -> None:
        if not self._buttons:
            return
        if not self._widths:
            widths = [self._measure(button) for button in self._buttons]
            if not any(width > 0 for width in widths):
                # The crumbs have not been styled or measured yet; try
                # again on the next frame.
                self._last_width = -1
                return
            self._widths = [
                width
                + (
                    self._measure(separator)
                    if separator is not None
                    else 0.0
                )
                for width, separator in zip(widths, self._separators)
            ]
            ellipsis_visible = self._ellipsis.get_visible()
            separator_visible = self._ellipsis_separator.get_visible()
            self._ellipsis.set_visible(True)
            self._ellipsis_separator.set_visible(True)
            self._ellipsis_width = self._measure(
                self._ellipsis
            ) + self._measure(self._ellipsis_separator)
            self._ellipsis.set_visible(ellipsis_visible)
            self._ellipsis_separator.set_visible(separator_visible)
        hidden = collapsed_leading_count(
            self._widths, available_width, self._ellipsis_width
        )
        self._last_width = available_width
        self._set_hidden(hidden)

    def _set_hidden(self, hidden: int) -> None:
        if hidden == self._hidden_count:
            return
        self._hidden_count = hidden
        for index, button in enumerate(self._buttons):
            button.set_visible(index >= hidden)
        for index, separator in enumerate(self._separators):
            if separator is not None:
                separator.set_visible(index >= hidden)
        self._ellipsis.set_visible(hidden > 0)
        self._ellipsis_separator.set_visible(hidden > 0)
        if hidden > 0:
            self._update_menu(self._segments[:hidden])

    def _update_menu(self, segments: Sequence[PathSegment]) -> None:
        self._menu.remove_all()
        for segment in segments:
            item = Gio.MenuItem.new(str(segment.path), None)
            item.set_action_and_target_value(
                "breadcrumb.activate",
                GLib.Variant.new_string(str(segment.path)),
            )
            self._menu.append_item(item)

    @staticmethod
    def _measure(widget: Gtk.Widget) -> float:
        return widget.measure(Gtk.Orientation.HORIZONTAL, -1)[1]

    # -- Callbacks --------------------------------------------------------

    def _on_crumb_clicked(
        self, _button: Gtk.Button, path: Path
    ) -> None:
        self._on_crumb_activated(path)

    def _on_menu_activate(
        self, _action: Gio.SimpleAction, parameter: GLib.Variant
    ) -> None:
        try:
            path = Path(parameter.get_string())
        except (AttributeError, TypeError):
            return
        self._on_crumb_activated(path)

    def _on_edit_clicked(self, _button: Gtk.Button) -> None:
        self.begin_edit()

    def _on_entry_activate(self, _entry: Gtk.Entry) -> None:
        if self._on_submit():
            # The submit hook normally calls set_path(), but the source
            # bar's reveal-only path re-shows the same folder without
            # calling set_current_folder(), so switch back here as well.
            self._show_crumbs()
            self._schedule_relayout()

    def _on_entry_focus_enter(
        self, _controller: Gtk.EventControllerFocus
    ) -> None:
        self._edit_focus_held = True

    def _on_entry_focus_leave(
        self, _controller: Gtk.EventControllerFocus
    ) -> None:
        # Entering edit mode can emit a leave before grab_focus() takes
        # effect; only a focus loss after an actual focus-in should revert.
        if not self._edit_focus_held:
            return
        self._edit_focus_held = False
        # Submitting or cancelling switches to the crumbs page first, so
        # this only reverts an edit abandoned by clicking elsewhere.
        if self._stack.get_visible_child_name() == "edit":
            self.cancel_edit()

    def _on_entry_key_pressed(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        _keycode: int,
        _state: Gdk.ModifierType,
    ) -> bool:
        if keyval == Gdk.KEY_Escape:
            self.cancel_edit()
            return True
        return False

    def _show_crumbs(self) -> None:
        self.clear_error()
        self._stack.set_visible_child_name("crumbs")

    @staticmethod
    def _set_accessible_label(widget: Gtk.Widget, text: str) -> None:
        try:
            widget.update_property(
                [Gtk.AccessibleProperty.LABEL], [text]
            )
        except (AttributeError, TypeError):
            pass

    # -- Layout -----------------------------------------------------------

    def _on_map(self, _widget: Gtk.Widget) -> None:
        if not self._tick_id:
            self._tick_id = self.add_tick_callback(self._on_tick)

    def _on_unmap(self, _widget: Gtk.Widget) -> None:
        if self._tick_id:
            self.remove_tick_callback(self._tick_id)
            self._tick_id = 0
        # Widths were measured under the old style/scale, so remeasure on
        # the next map.  _hidden_count is intentionally kept: visibility
        # flags survive a map/unmap cycle and _rebuild_crumbs() resets the
        # counter on path changes, so _set_hidden()'s equality check holds.
        self._last_width = -1
        self._widths = []
        self._ellipsis_width = 0.0

    def _on_tick(
        self, _widget: Gtk.Widget, _clock: Gdk.FrameClock
    ) -> bool:
        if self._stack.get_visible_child_name() != "crumbs":
            return GLib.SOURCE_CONTINUE
        width = self._crumbs_box.get_width()
        if width > 0 and width != self._last_width:
            self._last_width = width
            self._relayout(width)
        return GLib.SOURCE_CONTINUE
