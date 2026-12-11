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

from gi.repository import Gio, GLib, Gtk

from .core import (
    resolve_path,
    resolve_path_input,
)
from .breadcrumb import BreadcrumbBar
from .folder_tree import (
    FolderTreePanel,
    _REVEAL_MAX_ATTEMPTS,
    _REVEAL_RETRY_MS,
    filter_info,
    sort_info,
)


__all__ = ["SourceTreePanel", "filter_info", "sort_info"]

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
            connect_activate=True,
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
        self.path_bar = BreadcrumbBar(
            on_crumb_activated=self._on_folder_activated,
            on_submit=self._on_path_activate,
            placeholder="Folder path",
            edit_tooltip="Edit source folder path",
            tooltip=(
                "Click a folder to open it; use the pencil to type an "
                "absolute path, ~/path, or a path relative to Home"
            ),
        )
        self.path_entry = self.path_bar.entry
        self.path_entry.connect("changed", self._on_path_changed)

        self.folder_button = Gtk.Button(icon_name="folder-open-symbolic")
        self.folder_button.add_css_class("flat")
        self.folder_button.set_tooltip_text("Browse for a source folder…")
        self._set_accessible_label(
            self.folder_button, "Browse for a source folder"
        )
        self.folder_button.connect("clicked", self._on_browse_clicked)

        path_row.append(self.path_bar)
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

    def _on_path_activate(self) -> bool:
        text = self.path_entry.get_text().strip()
        try:
            folder = self._resolve_entry(text)
        except ValueError as exc:
            self._reject_path(str(exc) or "Type a folder path first.")
            return False
        if not folder.is_dir():
            self._reject_path(f"Not a folder: {folder}")
            return False
        self.path_entry.remove_css_class("error")
        self._on_folder_activated(folder)
        return True

    def _resolve_entry(self, text: str) -> Path:
        return resolve_path_input(text, self._home)

    def _reject_path(self, message: str) -> None:
        self.path_entry.add_css_class("error")
        self._on_error(message)

    def _on_browse_clicked(self, _button: Gtk.Button) -> None:
        self._on_browse()

    # -- Current folder ---------------------------------------------------

    def set_current_folder(self, folder: Path | None) -> None:
        """Highlight *folder* in the tree and show it in the path bar."""

        self.path_bar.set_path(folder)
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
