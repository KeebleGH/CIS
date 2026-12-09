"""Collapsible source-folder tree for picking the folder to sort.

The tree is rooted at the user's Home folder and only shows visible
subfolders.  Each folder can be expanded lazily; expanding a folder loads
its children asynchronously through ``Gtk.DirectoryList``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from .core import (
    has_visible_subfolder,
    natural_key,
    resolve_path,
    resolve_path_input,
)

_LISTING_ATTRIBUTES = (
    "standard::name,standard::display-name,standard::type,"
    "standard::is-hidden,standard::file"
)

_REVEAL_RETRY_MS = 50
_REVEAL_MAX_ATTEMPTS = 60


def make_directory_list(file_obj: Gio.File) -> Gtk.DirectoryList:
    """Return a directory listing model for *file_obj*."""

    return Gtk.DirectoryList(
        file=file_obj, attributes=_LISTING_ATTRIBUTES
    )


def filter_info(info: Gio.FileInfo) -> bool:
    """True for a visible directory entry."""

    if not isinstance(info, Gio.FileInfo):
        return False
    name = info.get_name()
    if not name or name.startswith("."):
        return False
    return info.get_file_type() == Gio.FileType.DIRECTORY


def sort_info(
    first: Gio.FileInfo, second: Gio.FileInfo, *_data
) -> int:
    """Sort two directory entries by natural name order."""

    first_key = natural_key(first.get_name())
    second_key = natural_key(second.get_name())
    return (first_key > second_key) - (first_key < second_key)


class FolderTreePanel(Gtk.Box):
    """Shared lazy folder-tree model and row plumbing."""

    def __init__(
        self,
        *,
        on_folder_activated: Callable[[Path], None],
        toggle_on_single_click: bool,
        spacing: int = 0,
    ) -> None:
        super().__init__(
            orientation=Gtk.Orientation.VERTICAL, spacing=spacing
        )
        self._on_folder_activated = on_folder_activated
        self._toggle_on_single_click = toggle_on_single_click
        self.root_list: Gtk.DirectoryList | None = None
        self.tree_model: Gtk.TreeListModel | None = None

        self.selection = Gtk.SingleSelection()
        self.selection.set_autoselect(False)
        self.selection.set_can_unselect(True)

        factory = Gtk.SignalListItemFactory()
        factory.connect("setup", self._on_row_setup)
        factory.connect("bind", self._on_row_bind)
        factory.connect("unbind", self._on_row_unbind)

        self.tree_view = Gtk.ListView(
            model=self.selection, factory=factory
        )
        self.tree_view.add_css_class("navigation-sidebar")
        self.tree_view.set_show_separators(False)
        self.tree_view.set_single_click_activate(False)
        self.tree_view.connect("activate", self._on_row_activate)

        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_vexpand(True)
        scrolled.set_child(self.tree_view)
        self.append(scrolled)

    # -- Model construction ----------------------------------------------

    def _make_sorted_model(
        self,
        listing: Gio.ListModel,
        filter_func=filter_info,
        *filter_data,
    ) -> Gtk.SortListModel:
        filtered = Gtk.FilterListModel(
            model=listing,
            filter=Gtk.CustomFilter.new(filter_func, *filter_data),
        )
        return Gtk.SortListModel(
            model=filtered,
            sorter=Gtk.CustomSorter.new(sort_info),
        )

    def _make_filtered_model(
        self,
        file_obj: Gio.File,
        filter_func=filter_info,
        *filter_data,
    ) -> Gtk.SortListModel:
        return self._make_sorted_model(
            make_directory_list(file_obj), filter_func, *filter_data
        )

    def _build_root_model(
        self,
        file_obj: Gio.File,
        filter_func=filter_info,
        *filter_data,
    ) -> Gtk.TreeListModel:
        self.root_list = make_directory_list(file_obj)
        sorted_model = self._make_sorted_model(
            self.root_list, filter_func, *filter_data
        )
        self.tree_model = Gtk.TreeListModel.new(
            sorted_model, False, False, self._create_child_model
        )
        self.selection.set_model(self.tree_model)
        return self.tree_model

    def _make_child_model(self, file_obj: Gio.File):
        return self._make_filtered_model(file_obj)

    def _create_child_model(self, info: Gio.FileInfo):
        """Return a child listing model, or ``None`` for dead chevrons."""

        if not isinstance(info, Gio.FileInfo):
            return None
        file_obj = info.get_attribute_object("standard::file")
        if not isinstance(file_obj, Gio.File):
            return None
        path = file_obj.get_path()
        if path is None:
            return None
        if not has_visible_subfolder(Path(path)):
            return None
        return self._make_child_model(file_obj)

    # -- Row rendering ----------------------------------------------------

    def _on_row_setup(
        self, _factory: Gtk.SignalListItemFactory, list_item: Gtk.ListItem
    ) -> None:
        expander = Gtk.TreeExpander()
        content = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=6
        )
        icon = Gtk.Image.new_from_icon_name("folder-symbolic")
        icon.add_css_class("dim-label")
        label = Gtk.Label(xalign=0.0)
        label.set_hexpand(True)
        label.set_ellipsize(Pango.EllipsizeMode.END)
        content.append(icon)
        content.append(label)
        content._folder_label = label
        content._folder_row = None

        gesture = Gtk.GestureClick()
        gesture.set_button(Gdk.BUTTON_PRIMARY)
        gesture.connect("released", self._on_content_clicked, content)
        content.add_controller(gesture)

        expander.set_child(content)
        list_item.set_child(expander)

    def _on_row_bind(
        self, _factory: Gtk.SignalListItemFactory, list_item: Gtk.ListItem
    ) -> None:
        expander = list_item.get_child()
        content = expander.get_child()
        row = list_item.get_item()
        if not isinstance(row, Gtk.TreeListRow):
            return
        info = row.get_item()
        name = info.get_name() if isinstance(info, Gio.FileInfo) else ""
        content._folder_label.set_text(name)
        content._folder_row = row
        expander.set_list_row(row)

    def _on_row_unbind(
        self, _factory: Gtk.SignalListItemFactory, list_item: Gtk.ListItem
    ) -> None:
        expander = list_item.get_child()
        content = expander.get_child()
        content._folder_row = None
        expander.set_list_row(None)

    def _on_content_clicked(
        self,
        _gesture: Gtk.GestureClick,
        n_press: int,
        _x: float,
        _y: float,
        content: Gtk.Box,
    ) -> None:
        row = content._folder_row
        if row is None:
            return
        if self._toggle_on_single_click:
            # Only the first press toggles: a double click also emits
            # n_press == 1 for its first press, but its second press must not
            # collapse the row again before the ListView activates it.
            if n_press != 1:
                return
            row.set_expanded(not row.get_expanded())
        else:
            self._activate_row(row)

    def _on_row_activate(
        self, _view: Gtk.ListView, position: int
    ) -> None:
        row = self.selection.get_item(position)
        if isinstance(row, Gtk.TreeListRow):
            self._activate_row(row)

    def _activate_row(self, row: Gtk.TreeListRow) -> None:
        info = row.get_item()
        if not isinstance(info, Gio.FileInfo):
            return
        file_obj = info.get_attribute_object("standard::file")
        if not isinstance(file_obj, Gio.File):
            return
        path = file_obj.get_path()
        if path is not None:
            self._on_folder_activated(Path(path))


class SourceTreePanel(FolderTreePanel):
    """Sidebar widget listing folders below Home."""

    def __init__(
        self,
        *,
        on_folder_activated: Callable[[Path], None],
        on_browse: Callable[[], None],
        on_error: Callable[[str], None],
    ) -> None:
        super().__init__(
            on_folder_activated=on_folder_activated,
            toggle_on_single_click=False,
            spacing=10,
        )
        self._on_browse = on_browse
        self._on_error = on_error
        self._home = resolve_path(Path.home())
        self._reveal_token = 0
        self._reveal_parts: tuple[str, ...] = ()
        self._reveal_rows: list[Gtk.TreeListRow] = []

        self.set_size_request(220, -1)
        self.set_margin_start(8)
        self.set_margin_end(8)
        self.set_margin_top(4)

        title = Gtk.Label(label="Source folders", xalign=0.0)
        title.add_css_class("sidebar-title")

        path_row = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=6
        )
        self.path_entry = Gtk.Entry()
        self.path_entry.set_hexpand(True)
        self.path_entry.set_placeholder_text("Folder path")
        self.path_entry.set_tooltip_text(
            "Type an absolute path, ~/path, or a path relative to Home "
            "and press Enter"
        )
        self.path_entry.connect("activate", self._on_path_activate)
        self.path_entry.connect("changed", self._on_path_changed)

        self.folder_button = Gtk.Button(icon_name="folder-open-symbolic")
        self.folder_button.add_css_class("flat")
        self.folder_button.set_tooltip_text("Browse for a source folder…")
        self._set_accessible_label(
            self.folder_button, "Browse for a source folder"
        )
        self.folder_button.connect("clicked", self._on_browse_clicked)

        path_row.append(self.path_entry)
        path_row.append(self.folder_button)
        # The shared base appends the scroller; prepend the header controls
        # so they stay above it.
        self.prepend(path_row)
        self.prepend(title)

        self._build_root_model(
            Gio.File.new_for_path(str(self._home))
        )

    # -- Path entry -------------------------------------------------------

    @staticmethod
    def _set_accessible_label(widget: Gtk.Widget, text: str) -> None:
        try:
            widget.update_property(
                [Gtk.AccessibleProperty.LABEL], [text]
            )
        except (AttributeError, TypeError):
            pass

    def _on_path_changed(self, _entry: Gtk.Entry) -> None:
        self.path_entry.remove_css_class("error")

    def _on_path_activate(self, _entry: Gtk.Entry) -> None:
        text = self.path_entry.get_text().strip()
        try:
            folder = self._resolve_entry(text)
        except ValueError as exc:
            self._reject_path(str(exc) or "Type a folder path first.")
            return
        if not folder.is_dir():
            self._reject_path(f"Not a folder: {folder}")
            return
        self.path_entry.remove_css_class("error")
        self._on_folder_activated(folder)

    def _resolve_entry(self, text: str) -> Path:
        return resolve_path_input(text, self._home)

    def _reject_path(self, message: str) -> None:
        self.path_entry.add_css_class("error")
        self._on_error(message)

    def _on_browse_clicked(self, _button: Gtk.Button) -> None:
        self._on_browse()

    # -- Current folder ---------------------------------------------------

    def set_current_folder(self, folder: Path | None) -> None:
        """Highlight *folder* in the tree and show it in the path box."""

        if folder is None:
            self.path_entry.set_text("")
            self.path_entry.remove_css_class("error")
        else:
            self.path_entry.set_text(str(folder))
            self.path_entry.set_position(-1)
            self.path_entry.remove_css_class("error")
        self.reveal(folder)

    def reveal(self, folder: Path | None) -> None:
        """Expand, select, and scroll to *folder* when it is below Home."""

        self._reveal_token += 1
        token = self._reveal_token
        self.selection.set_selected(Gtk.INVALID_LIST_POSITION)
        self._reveal_rows = []

        if folder is None:
            return

        target = resolve_path(Path(folder))
        try:
            relative = target.relative_to(self._home)
        except ValueError:
            return

        if not relative.parts:
            return

        self._reveal_parts = relative.parts
        GLib.timeout_add(0, self._reveal_step, token, 0, 0)

    def _reveal_step(
        self, token: int, depth: int, attempts: int
    ) -> bool:
        if token != self._reveal_token:
            return False

        parts = self._reveal_parts
        if depth >= len(parts):
            return False

        if depth == 0:
            children = self.tree_model
            row = self._find_row(children, parts[depth])
        else:
            parent = self._reveal_rows[depth - 1]
            if not parent.get_expanded():
                parent.set_expanded(True)
            children = parent.get_children()
            if children is None:
                return self._retry_reveal(token, depth, attempts)
            row = self._find_child_row(parent, children, parts[depth])

        if row is None:
            if depth == 0 and not self.root_list.is_loading():
                if attempts >= 2:
                    return False
            return self._retry_reveal(token, depth, attempts)

        if len(self._reveal_rows) > depth:
            self._reveal_rows[depth] = row
        else:
            self._reveal_rows.append(row)

        if depth < len(parts) - 1:
            if not row.is_expandable():
                return False
            if not row.get_expanded():
                row.set_expanded(True)
            GLib.timeout_add(
                _REVEAL_RETRY_MS,
                self._reveal_step,
                token,
                depth + 1,
                0,
            )
            return False

        position = row.get_position()
        if position == Gtk.INVALID_LIST_POSITION:
            return self._retry_reveal(token, depth, attempts)
        self.selection.set_selected(position)
        self.tree_view.scroll_to(
            position, Gtk.ListScrollFlags.NONE, None
        )
        return False

    def _retry_reveal(
        self, token: int, depth: int, attempts: int
    ) -> bool:
        if attempts >= _REVEAL_MAX_ATTEMPTS:
            return False
        GLib.timeout_add(
            _REVEAL_RETRY_MS,
            self._reveal_step,
            token,
            depth,
            attempts + 1,
        )
        return False

    @staticmethod
    def _find_row(model, name: str) -> Gtk.TreeListRow | None:
        try:
            count = model.get_n_items()
        except AttributeError:
            return None
        for position in range(count):
            item = model.get_item(position)
            if not isinstance(item, Gtk.TreeListRow):
                continue
            info = item.get_item()
            if (
                isinstance(info, Gio.FileInfo)
                and info.get_name() == name
            ):
                return item
        return None

    @staticmethod
    def _find_child_row(
        parent: Gtk.TreeListRow, model, name: str
    ) -> Gtk.TreeListRow | None:
        """Find a child row by name.

        Depending on the GTK version, ``TreeListRow.get_children()`` exposes
        either ``Gtk.TreeListRow`` items or the raw child model items.  Match
        either shape and use ``get_child_row()`` for the wrapped result.
        """

        try:
            count = model.get_n_items()
        except AttributeError:
            return None
        for position in range(count):
            item = model.get_item(position)
            if isinstance(item, Gtk.TreeListRow):
                item = item.get_item()
            if (
                isinstance(item, Gio.FileInfo)
                and item.get_name() == name
            ):
                return parent.get_child_row(position)
        return None
