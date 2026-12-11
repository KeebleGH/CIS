"""Destination tree, path entry and folder search behaviour."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from ..click_dispatch import HeldClickDispatcher
from ..core import (
    create_folder,
    find_folders,
    find_folders_recursive,
    matches_query,
    validate_folder_name,
)

class _DestinationMixin:
    """Destination tree, path entry and folder search behaviour."""

    def _on_dest_crumb_activated(self, path: Path) -> bool:
        """Re-root the destination tree from a clicked breadcrumb."""

        accepted = self._apply_dest_root(path, from_user=True)
        if not accepted:
            # A deleted crumb shows only a toast; do not leave the hidden
            # edit entry carrying an error highlight into crumbs mode.
            self.dest_breadcrumb.clear_error()
        return accepted

    def _on_dest_tree_double_activated(self, path: Path) -> None:
        """Re-root the destination tree on a double-clicked folder row."""
        self._on_dest_crumb_activated(path)

    def _apply_dest_root(self, path: Path, from_user: bool) -> bool:
        path = path.expanduser()
        try:
            path = path.resolve()
        except (OSError, RuntimeError):
            path = path.absolute()

        if not path.is_dir():
            if from_user:
                self.dest_entry.add_css_class("error")
                self._toast(f"Not a folder: {path}")
            return False

        self._cancel_suggestions()
        self.dest_root = path
        self._dest_root_auto = not from_user
        self._dest_error = None
        self.dest_tree.set_root(path, excluded=self.folder)
        if self.folder_search.get_text():
            self.folder_search.set_text("")
        self.dest_breadcrumb.set_path(path)
        self._refresh_dest_folders()
        if from_user:
            self._settings = replace(
                self._settings, last_dest_folder=str(path)
            )
            self._save_preferences()
        return True

    def _refresh_dest_folders(self) -> None:
        if self.dest_root is None:
            self._dest_folders = []
            self._dest_folders_deep = []
            self._dest_error = None
            self.dest_tree.set_root(None, excluded=self.folder)
            self._show_dest_tree_or_empty()
            return

        try:
            self._dest_folders = find_folders(
                self.dest_root, exclude=self.folder
            )
            self._dest_folders_deep = find_folders_recursive(
                self.dest_root, exclude=self.folder
            )
        except OSError as exc:
            self._dest_folders = []
            self._dest_folders_deep = []
            reason = exc.strerror or str(exc)
            self._dest_error = f"Can't read {self.dest_root}:\n{reason}"
            self.dest_tree.set_root(None, excluded=self.folder)
            self._show_dest_tree_or_empty()
            # Do not leave stale suggestion rows pointing at folders we can
            # no longer read.
            self._restart_suggestions_if_viewing()
            return

        self._dest_error = None
        self.dest_tree.set_root(self.dest_root, excluded=self.folder)
        if self.folder_search.get_text().strip():
            self._render_search_results()
        else:
            self._show_dest_tree_or_empty()
        self._restart_suggestions_if_viewing()

    def _render_search_results(self) -> None:
        """Render filtered destination folders for the active query."""

        query = self.folder_search.get_text().strip()
        if not query:
            return

        child = self.folder_box.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self.folder_box.remove(child)
            child = next_child

        if self.dest_root is None:
            self._dest_folders = []
            self._dest_folders_deep = []
            self.folders_count.set_text("0")
            self._show_dest_empty("Open a folder to choose destinations.")
            return

        if self._dest_error is not None:
            self.folders_count.set_text("0")
            self._show_dest_empty(self._dest_error)
            return

        folders = [
            folder
            for folder in self._dest_folders_deep
            if matches_query(folder.name, query)
        ]

        create_name = self._create_name_for_query(query)
        if create_name is not None:
            self.folder_box.append(self._make_create_button(create_name))
        for folder in folders:
            self.folder_box.append(self._make_folder_button(folder))

        total = len(self._dest_folders_deep)
        self.folders_count.set_text(
            f"{len(folders)} / {total}" if total else "0"
        )

        if folders or create_name is not None:
            self.folder_stack.set_visible_child_name("list")
        elif total == 0:
            self._show_dest_empty(
                f"No folders to sort into inside {self.dest_root}."
            )
        else:
            self._show_dest_empty(f'No folders match "{query}".')

    def _show_dest_tree_or_empty(self) -> None:
        if self.dest_root is None:
            self.folders_count.set_text("0")
            self._show_dest_empty("Open a folder to choose destinations.")
        elif self._dest_error is not None:
            self.folders_count.set_text("0")
            self._show_dest_empty(self._dest_error)
        else:
            self.folders_count.set_text(str(len(self._dest_folders)))
            if not self._dest_folders:
                self._show_dest_empty(
                    f"No folders to sort into inside {self.dest_root}."
                )
            else:
                self.folder_stack.set_visible_child_name("tree")

    def _show_dest_empty(self, message: str) -> None:
        self.folder_empty.set_text(message)
        self.folder_stack.set_visible_child_name("empty")

    def _create_name_for_query(self, query: str) -> str | None:
        """Return the new folder name offered for *query*, or ``None``.

        A create row is only offered when the query is a valid single folder
        name, does not already name an entry in the destination folder, and
        does not collide with a destination folder by case.
        """

        if not query or self.dest_root is None:
            return None
        try:
            name = validate_folder_name(query)
        except ValueError:
            return None

        candidate = self.dest_root / name
        if candidate.exists() or candidate.is_symlink():
            return None
        if (
            self.folder is not None
            and candidate.parent == self.folder.parent
            and name.casefold() == self.folder.name.casefold()
        ):
            # The source folder is hidden from the list, but it is still on
            # disk and cannot be recreated as a destination.
            return None
        folded = name.casefold()
        if any(
            folder.name.casefold() == folded for folder in self._dest_folders
        ):
            return None
        return name

    def _on_folder_search_changed(self, _entry: Gtk.SearchEntry) -> None:
        if self.folder_search.get_text().strip():
            self._render_search_results()
        else:
            self._show_dest_tree_or_empty()

    def _on_folder_search_activate(self, _entry: Gtk.SearchEntry) -> None:
        query = self.folder_search.get_text().strip()
        if not query or not self.images:
            return
        if self.dest_root is None:
            self._toast("Choose a destination folder first.")
            return

        try:
            name = validate_folder_name(query)
        except ValueError as exc:
            # Validate before matching so a stray "." or leading dot can't
            # silently move the image into a folder that merely contains it.
            self._toast(str(exc))
            return

        candidate = self.dest_root / name
        if self._is_source_name(candidate, name):
            self._toast("That's the folder being sorted.")
            return
        if candidate.is_dir():
            # The folder may have been created outside the app since the
            # list was last refreshed.
            if candidate not in self._dest_folders:
                self._refresh_dest_folders()
            self._move_to(candidate)
            return
        if candidate.exists() or candidate.is_symlink():
            self._toast(f'"{name}" already exists.')
            return

        exact_matches = [
            folder
            for folder in self._dest_folders_deep
            if folder.name.casefold() == name.casefold()
        ]
        if len(exact_matches) == 1:
            self._move_to(exact_matches[0])
            return
        if len(exact_matches) > 1:
            self._toast(
                f"{len(exact_matches)} folders match — click one, or refine "
                "the search."
            )
            return

        matches = [
            folder
            for folder in self._dest_folders_deep
            if matches_query(folder.name, name)
        ]
        if len(matches) == 1:
            self._move_to(matches[0])
            return
        if len(matches) > 1:
            self._toast(
                f"{len(matches)} folders match — click one, or refine the "
                "search."
            )
            return

        self._create_and_move(name)

    def _create_and_move(self, name: str) -> None:
        if self.dest_root is None:
            self._toast("Choose a destination folder first.")
            return
        if not self.images:
            return

        candidate = self.dest_root / name
        if self._is_source_name(candidate, name):
            self._toast("That's the folder being sorted.")
            return

        try:
            folder = create_folder(self.dest_root, name)
        except ValueError as exc:
            self._toast(str(exc))
            return
        except FileExistsError:
            if candidate.is_dir():
                # A folder appeared between the search and the mkdir.
                self._refresh_dest_folders()
                self._move_to(candidate)
            else:
                self._toast(f'"{name}" already exists.')
                self._refresh_dest_folders()
            return
        except OSError as exc:
            reason = exc.strerror or str(exc)
            self._show_error("Couldn't create the folder", reason)
            return

        self._refresh_dest_folders()
        self.folder_search.set_text("")
        self._move_to(folder)

    def _is_source_folder(self, candidate: Path) -> bool:
        if self.folder is None:
            return False
        try:
            return candidate.resolve() == self.folder.resolve()
        except (OSError, RuntimeError):
            return candidate.absolute() == self.folder.absolute()

    def _is_source_name(self, candidate: Path, name: str) -> bool:
        """True when *candidate* is the source folder, including when a
        case-insensitive filesystem would not reveal it as the same path."""

        if self._is_source_folder(candidate):
            return True
        return (
            self.folder is not None
            and candidate.parent == self.folder.parent
            and name.casefold() == self.folder.name.casefold()
        )

    def _get_folder_click_dispatcher(self) -> HeldClickDispatcher:
        """Return the click dispatcher shared by search and suggestion rows."""

        dispatcher = getattr(self, "_folder_click_dispatcher", None)
        if dispatcher is None:
            dispatcher = HeldClickDispatcher(
                on_single_click=lambda path: self._move_to(path),
                on_double_click=lambda path: (
                    self._on_dest_crumb_activated(path)
                ),
            )
            self._folder_click_dispatcher = dispatcher
        return dispatcher

    def _wire_folder_row(
        self, button: Gtk.Button, folder: Path
    ) -> None:
        """Defer a click on *button*; a double click re-roots the tree.

        The gesture runs in the capture phase because the button's own gesture
        claims the release and would hide it from a regular row gesture.
        """

        dispatcher = self._get_folder_click_dispatcher()
        gesture = Gtk.GestureClick()
        gesture.set_button(Gdk.BUTTON_PRIMARY)
        gesture.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        gesture.connect(
            "released",
            lambda g, n_press, _x, _y: dispatcher.click(
                folder, g, n_press
            ),
        )
        gesture.connect("stopped", lambda g: dispatcher.stopped(g))
        gesture.connect(
            "cancel", lambda g, _sequence: dispatcher.cancelled(g)
        )
        button.add_controller(gesture)
        # Enter/Space on a focused row moves immediately: no pointer double
        # click can follow, so there is nothing to wait for.
        button.connect(
            "activate", lambda _button: dispatcher.send_now(folder)
        )

    def _make_create_button(self, name: str) -> Gtk.Button:
        button = Gtk.Button()
        button.add_css_class("flat")
        button.add_css_class("dest-button")
        button.set_halign(Gtk.Align.FILL)
        button.set_hexpand(True)
        button.set_tooltip_text(
            f"Create {self.dest_root / name} and move the current image there"
        )

        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        row.set_hexpand(True)

        icon = Gtk.Image.new_from_icon_name("folder-new-symbolic")
        icon.add_css_class("dim-label")
        row.append(icon)

        label = Gtk.Label(label=f'Create "{name}"', xalign=0.0)
        label.set_hexpand(True)
        label.set_ellipsize(Pango.EllipsizeMode.END)
        row.append(label)

        button.set_child(row)
        button.connect(
            "clicked",
            lambda _button, target=name: self._create_and_move(target),
        )
        return button

    def _make_folder_button(self, folder: Path) -> Gtk.Button:
        button = Gtk.Button()
        button.add_css_class("flat")
        button.add_css_class("dest-button")
        button.set_halign(Gtk.Align.FILL)
        button.set_hexpand(True)
        button.set_tooltip_text(str(folder))

        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        row.set_hexpand(True)

        icon = Gtk.Image.new_from_icon_name("folder-symbolic")
        icon.add_css_class("dim-label")
        row.append(icon)

        label = Gtk.Label(label=folder.name, xalign=0.0)
        label.set_hexpand(True)
        label.set_ellipsize(Pango.EllipsizeMode.END)

        parent_text = self._suggestion_parent_label(folder)
        if parent_text is None:
            row.append(label)
        else:
            text_box = Gtk.Box(
                orientation=Gtk.Orientation.VERTICAL, spacing=0
            )
            text_box.set_hexpand(True)
            text_box.append(label)

            parent = Gtk.Label(label=parent_text, xalign=0.0)
            parent.add_css_class("suggestion-parent")
            parent.set_ellipsize(Pango.EllipsizeMode.END)
            text_box.append(parent)
            row.append(text_box)

        button.set_child(row)
        self._wire_folder_row(button, folder)
        return button

    def _apply_dest_from_entry(self) -> bool:
        text = self.dest_entry.get_text().strip()
        if not text:
            self.dest_entry.add_css_class("error")
            self._toast("Type a folder path first.")
            return False
        return self._apply_dest_root(Path(text), from_user=True)

    def _on_dest_entry_activate(self) -> bool:
        return self._apply_dest_from_entry()

    def _on_dest_entry_changed(self, _entry: Gtk.Entry) -> None:
        self.dest_entry.remove_css_class("error")

    def _on_dest_browse_clicked(self, _button: Gtk.Button) -> None:
        dialog = Gtk.FileDialog(title="Choose destination folder", modal=True)
        start = self.dest_root or (self.folder.parent if self.folder else None)
        if start is not None:
            dialog.set_initial_folder(Gio.File.new_for_path(str(start)))
        dialog.select_folder(self, None, self._on_dest_folder_chosen)

    def _on_dest_folder_chosen(self, dialog: Gtk.FileDialog, result) -> None:
        try:
            gfile = dialog.select_folder_finish(result)
        except GLib.Error:
            return
        path = gfile.get_path() if gfile is not None else None
        if path:
            self._apply_dest_root(Path(path), from_user=True)
