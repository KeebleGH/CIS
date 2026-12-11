"""Shared lazy folder-tree model, filtering and row plumbing."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from .click_dispatch import HeldClickDispatcher
from .core import (
    has_visible_subfolder,
    natural_key,
)

_REVEAL_RETRY_MS = 50
_REVEAL_MAX_ATTEMPTS = 60

_LISTING_ATTRIBUTES = (
    "standard::name,standard::display-name,standard::type,"
    "standard::is-hidden,standard::file"
)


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

    _on_folder_double_activated: Callable[[Path], None] | None = None
    _restore_token = 0

    def __init__(
        self,
        *,
        on_folder_activated: Callable[[Path], None],
        connect_activate: bool,
        on_folder_double_activated: Callable[[Path], None] | None = None,
        spacing: int = 0,
    ) -> None:
        super().__init__(
            orientation=Gtk.Orientation.VERTICAL, spacing=spacing
        )
        self._on_folder_activated = on_folder_activated
        self._on_folder_double_activated = on_folder_double_activated
        self._restore_token = 0
        self._restore_paths: list[Path] = []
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
        if connect_activate:
            self.tree_view.connect("activate", self._on_row_activate)

        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_vexpand(True)
        scrolled.set_child(self.tree_view)
        self.append(scrolled)

    # -- Deferred clicks --------------------------------------------------

    @property
    def _click_dispatch(self) -> HeldClickDispatcher:
        dispatcher = self.__dict__.get("_click_dispatch_state")
        if dispatcher is None:
            double = self._on_folder_double_activated
            dispatcher = HeldClickDispatcher(
                on_single_click=lambda path: self._on_folder_activated(
                    path
                ),
                on_double_click=(
                    None
                    if double is None
                    else lambda path: double(path)
                ),
            )
            pending = self.__dict__.pop("_pending_click_fallback", None)
            if pending is not None:
                dispatcher.pending = pending
            self.__dict__["_click_dispatch_state"] = dispatcher
        return dispatcher

    @property
    def _pending_click(self) -> tuple[Path, object] | None:
        """The held click, exposed for inspection and tests."""

        dispatcher = self.__dict__.get("_click_dispatch_state")
        if dispatcher is not None:
            return dispatcher.pending
        return self.__dict__.get("_pending_click_fallback")

    @_pending_click.setter
    def _pending_click(self, value: tuple[Path, object] | None) -> None:
        dispatcher = self.__dict__.get("_click_dispatch_state")
        if dispatcher is not None:
            dispatcher.pending = value
        else:
            self.__dict__["_pending_click_fallback"] = value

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

    # -- Expansion state --------------------------------------------------

    def collect_expanded_paths(self) -> list[Path]:
        """Return expanded row paths, including restores still in flight."""

        model = getattr(self, "tree_model", None)
        paths: list[Path] = []
        if model is not None:
            self._collect_expanded_rows(model, paths)
        for path in getattr(self, "_restore_paths", []):
            path = Path(path)
            if path not in paths:
                paths.append(path)
        return paths

    def _collect_expanded_rows(self, model, paths: list[Path]) -> None:
        """Append the paths of expanded rows below *model* to *paths*."""

        try:
            count = model.get_n_items()
        except AttributeError:
            return
        for position in range(count):
            row = model.get_item(position)
            if not self._is_tree_row(row):
                continue
            if not row.get_expanded():
                continue
            path = self._row_path(row)
            if path is not None:
                paths.append(path)
            # GTK only creates child models for expanded rows, so this also
            # finds expanded descendants without loading anything new.
            children = row.get_children()
            if children is not None:
                self._collect_expanded_rows(children, paths)

    def restore_expanded_paths(
        self, paths: list[Path], root: Path
    ) -> None:
        """Re-expand *paths* that lie below *root* as their rows load.

        The rows are expanded one level at a time because ``Gtk.DirectoryList``
        fills lazy child models asynchronously.  A newer restore cancels any
        walks still in flight.
        """

        self.cancel_expansion_restore()
        token = self._restore_token
        if self.tree_model is None:
            return

        root = Path(root)
        for path in paths:
            path = Path(path)
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
            if not relative.parts:
                continue
            if path in self._restore_paths:
                continue
            self._restore_paths.append(path)
            GLib.timeout_add(
                0,
                self._restore_step,
                token,
                path,
                relative.parts,
                0,
                0,
                [],
            )

    def cancel_expansion_restore(self) -> None:
        """Invalidate in-flight restores and forget their recorded paths."""

        self._restore_token += 1
        self._restore_paths = []

    def _restore_step(
        self,
        token: int,
        path: Path,
        parts: tuple[str, ...],
        depth: int,
        attempts: int,
        rows: list[Gtk.TreeListRow],
    ) -> bool:
        if token != self._restore_token:
            return False
        if self.tree_model is None or depth >= len(parts):
            self._finish_restore(path)
            return False

        if depth == 0:
            root = path.parents[len(parts) - 1]
            row = self._find_row_by_path(
                self.tree_model, root.joinpath(parts[0])
            )
        else:
            parent = rows[depth - 1]
            if not parent.get_expanded():
                parent.set_expanded(True)
            children = parent.get_children()
            if children is None:
                return self._retry_restore(
                    token, path, parts, depth, attempts, rows
                )
            row = self._find_child_row(parent, children, parts[depth])

        if row is None:
            if depth == 0 and self.root_list is not None:
                if (
                    not self.root_list.is_loading()
                    and attempts >= 2
                ):
                    self._finish_restore(path)
                    return False
            return self._retry_restore(
                token, path, parts, depth, attempts, rows
            )

        if len(rows) > depth:
            rows[depth] = row
        else:
            rows.append(row)

        if depth < len(parts) - 1:
            if not row.is_expandable():
                self._finish_restore(path)
                return False
            if not row.get_expanded():
                row.set_expanded(True)
            GLib.timeout_add(
                _REVEAL_RETRY_MS,
                self._restore_step,
                token,
                path,
                parts,
                depth + 1,
                0,
                rows,
            )
            return False

        if row.is_expandable() and not row.get_expanded():
            row.set_expanded(True)
        self._finish_restore(path)
        return False

    def _retry_restore(
        self,
        token: int,
        path: Path,
        parts: tuple[str, ...],
        depth: int,
        attempts: int,
        rows: list[Gtk.TreeListRow],
    ) -> bool:
        if attempts >= _REVEAL_MAX_ATTEMPTS:
            self._finish_restore(path)
            return False
        GLib.timeout_add(
            _REVEAL_RETRY_MS,
            self._restore_step,
            token,
            path,
            parts,
            depth,
            attempts + 1,
            rows,
        )
        return False

    def _finish_restore(self, path: Path) -> None:
        """Drop *path* from the set of restores still waiting to apply."""

        pending = getattr(self, "_restore_paths", None)
        if pending is not None and path in pending:
            pending.remove(path)

    def _find_row_by_path(
        self, model, path: Path
    ) -> Gtk.TreeListRow | None:
        """Return the row backed by *path* in the flattened tree model."""

        try:
            count = model.get_n_items()
        except AttributeError:
            return None
        target = Path(path)
        for position in range(count):
            row = model.get_item(position)
            if not self._is_tree_row(row):
                continue
            if self._row_path(row) == target:
                return row
        return None

    @staticmethod
    def _is_tree_row(item) -> bool:
        """True when *item* behaves like a ``Gtk.TreeListRow``."""

        return isinstance(item, Gtk.TreeListRow) or (
            hasattr(item, "get_item") and hasattr(item, "get_expanded")
        )

    @staticmethod
    def _find_row(model, name: str) -> Gtk.TreeListRow | None:
        try:
            count = model.get_n_items()
        except AttributeError:
            return None
        for position in range(count):
            item = model.get_item(position)
            if not FolderTreePanel._is_tree_row(item):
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
            if FolderTreePanel._is_tree_row(item):
                item = item.get_item()
            if (
                isinstance(item, Gio.FileInfo)
                and item.get_name() == name
            ):
                return parent.get_child_row(position)
        return None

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
        gesture.connect("stopped", self._on_gesture_stopped)
        gesture.connect("cancel", self._on_gesture_cancelled)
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
        gesture: Gtk.GestureClick,
        n_press: int,
        _x: float,
        _y: float,
        content: Gtk.Box,
    ) -> None:
        row = content._folder_row
        path = self._row_path(row)
        self._click_dispatch.click(path, gesture, n_press)

    def _on_gesture_stopped(self, gesture: Gtk.GestureClick) -> None:
        self._click_dispatch.stopped(gesture)

    def _on_gesture_cancelled(
        self, gesture: Gtk.GestureClick, _sequence
    ) -> None:
        self._click_dispatch.cancelled(gesture)

    def _flush_pending(self) -> None:
        self._click_dispatch.flush()

    def _on_row_activate(
        self, _view: Gtk.ListView, position: int
    ) -> None:
        row = self.selection.get_item(position)
        if not isinstance(row, Gtk.TreeListRow):
            return
        path = self._row_path(row)
        if path is None:
            self._click_dispatch.flush()
            return
        self._click_dispatch.activate(path)

    def _row_path(self, row: Gtk.TreeListRow | None) -> Path | None:
        if row is None:
            return None
        info = row.get_item()
        if not isinstance(info, Gio.FileInfo):
            return None
        file_obj = info.get_attribute_object("standard::file")
        if not isinstance(file_obj, Gio.File):
            return None
        path = file_obj.get_path()
        if path is None:
            return None
        return Path(path)

    def _activate_row(self, row: Gtk.TreeListRow) -> None:
        path = self._row_path(row)
        if path is not None:
            self._on_folder_activated(path)
