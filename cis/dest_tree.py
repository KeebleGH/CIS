"""Lazy destination-folder tree for choosing where to move an image.

The tree is rooted at the destination folder.  It reuses the source tree's
listing, filtering, sorting, and row plumbing, hides the source folder
currently being sorted, and guards against symlinks that point back to the
directory being listed or to one of its ancestors.  Those links would
otherwise let lazy expansion walk upward forever.

Use the row's chevron to expand or collapse it.  A single click on the row
content moves the current image into that folder; the send is held until GTK's
double-click window closes so a double click is not misread as a move.  A
double click re-roots the tree on the clicked folder without moving the image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import gi

gi.require_version("Gtk", "4.0")

from gi.repository import Gio

from .source_tree import FolderTreePanel, filter_info


def _same_path(first: Path, second: Path) -> bool:
    """Compare paths by resolved location, falling back to absolute paths."""

    try:
        return first.resolve() == second.resolve()
    except (OSError, RuntimeError, ValueError):
        return first.absolute() == second.absolute()


def _same_optional_path(
    first: Path | None, second: Path | None
) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return _same_path(first, second)


class DestTreePanel(FolderTreePanel):
    """Sidebar widget listing the destination folders as a tree."""

    def __init__(
        self,
        *,
        on_folder_activated: Callable[[Path], None],
        on_folder_double_activated: Callable[[Path], None],
    ) -> None:
        super().__init__(
            on_folder_activated=on_folder_activated,
            connect_activate=True,
            on_folder_double_activated=on_folder_double_activated,
        )
        self._root: Path | None = None
        self._excluded: Path | None = None
        self._built = False

    # -- Model construction ----------------------------------------------

    def set_root(
        self, root: Path | None, excluded: Path | None
    ) -> None:
        """Point the tree at *root*, hiding *excluded* from every listing."""

        root = Path(root) if root is not None else None
        excluded = Path(excluded) if excluded is not None else None
        if (
            self._built
            and _same_optional_path(root, self._root)
            and _same_optional_path(excluded, self._excluded)
        ):
            return

        expanded = self.collect_expanded_paths()
        self._root = root
        self._excluded = excluded
        self._built = True
        self.root_list = None
        self.tree_model = None

        if root is None:
            self.cancel_expansion_restore()
            self.selection.set_model(None)
            return

        file_obj = Gio.File.new_for_path(str(root))
        self._build_root_model(file_obj, self._filter_info, file_obj)
        if excluded is not None:
            expanded = [
                path
                for path in expanded
                if not _same_path(path, excluded)
                and excluded not in path.parents
            ]
        self.restore_expanded_paths(expanded, root)

    def _make_child_model(self, file_obj: Gio.File):
        return self._make_filtered_model(
            file_obj, self._filter_info, file_obj
        )

    def _filter_info(
        self,
        info: Gio.FileInfo,
        listing_file: Gio.File | None = None,
    ) -> bool:
        if not filter_info(info):
            return False
        file_obj = info.get_attribute_object("standard::file")
        if not isinstance(file_obj, Gio.File):
            return False
        path = file_obj.get_path()
        if path is None:
            return False
        entry = Path(path)
        if self._excluded is not None and _same_path(
            entry, self._excluded
        ):
            return False
        return not self._resolves_to_listed_or_ancestor(
            entry, listing_file
        )

    @staticmethod
    def _resolves_to_listed_or_ancestor(
        entry: Path, listing_file: Gio.File | None
    ) -> bool:
        """True when *entry* resolves to the listing or one of its parents."""

        if not isinstance(listing_file, Gio.File):
            return False
        listing_path = listing_file.get_path()
        if listing_path is None:
            return False
        try:
            resolved_entry = entry.resolve()
            resolved_listing = Path(listing_path).resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        return (
            resolved_entry == resolved_listing
            or resolved_entry in resolved_listing.parents
        )
