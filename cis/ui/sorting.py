"""Sorting actions: move, skip, remove, undo and folder selection."""

from __future__ import annotations

from .. import ml_env

from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Gio, GLib, Gtk

from ..core import MoveRecord, find_images, move_image, undo_move

class _SortingMixin:
    """Sorting actions: move, skip, remove, undo and folder selection."""

    def _move_to(self, target: Path) -> None:
        if not self.images:
            return

        source = self.images[self.index]
        try:
            destination = move_image(source, target)
        except OSError as exc:
            self._show_error("Couldn't move the image", str(exc))
            self._refresh_dest_folders()
            return

        if not self._clip_destination_is_blocked(target):
            self._relocate_cached_image(source, destination)

        self._undo_stack.append(MoveRecord(source, destination))
        self._update_undo_button()

        self.images.pop(self.index)
        self.sorted_count += 1

        if self.images:
            if self.index >= len(self.images):
                self.index = len(self.images) - 1
            self._show_current()
        else:
            self._show_sorted()

        self._toast(f"Moved to {target.name}")

    def skip(self) -> None:
        if len(self.images) <= 1:
            return
        self.index = (self.index + 1) % len(self.images)
        self._show_current()

    def remove_current(self) -> None:
        """Move the current image to the trash and show the next one."""

        if not self.images:
            return

        path = self.images[self.index]
        try:
            self._trash_image(path)
        except (GLib.Error, OSError) as exc:
            message = exc.message if isinstance(exc, GLib.Error) else str(exc)
            self._show_error("Couldn't remove the image", message)
            return

        self.images.pop(self.index)
        if self.images:
            if self.index >= len(self.images):
                self.index = len(self.images) - 1
            self._show_current()
        else:
            self.index = 0
            self._show_no_images_left()

        self._toast(f"Moved {path.name} to Trash")

    @staticmethod
    def _trash_image(path: Path) -> None:
        if not Gio.File.new_for_path(str(path)).trash(None):
            raise OSError(f"Couldn't move {path.name} to the trash.")

    def undo_last(self) -> None:
        if not self._undo_stack:
            return

        record = self._undo_stack.pop()
        try:
            restored = undo_move(record)
        except FileNotFoundError:
            self._update_undo_button()
            self._toast("That moved file is no longer there.")
            return
        except OSError as exc:
            self._undo_stack.append(record)
            self._update_undo_button()
            self._show_error("Couldn't undo the move", str(exc))
            return

        self._update_undo_button()

        if not self._clip_destination_is_blocked(record.source.parent):
            self._relocate_cached_image(record.destination, restored)

        if self.folder is None or record.source.parent != self.folder:
            self._schedule_suggestions()
            self._toast(f"Restored {restored.name}")
            return

        self.sorted_count = max(0, self.sorted_count - 1)
        try:
            self.images = find_images(self.folder)
        except OSError:
            self.images = []

        if restored in self.images:
            self.index = self.images.index(restored)
        else:
            self.index = 0

        if self.images:
            self.sidebar.set_visible(True)
            self.stack.set_visible_child_name("viewer")
            self._show_current()

        self._toast(f"Restored {restored.name}")

    def _update_undo_button(self) -> None:
        self.undo_button.set_sensitive(bool(self._undo_stack))

    def choose_folder(self) -> None:
        dialog = Gtk.FileDialog(title="Open a folder of fanart", modal=True)
        start = self.folder or Path.home()
        dialog.set_initial_folder(Gio.File.new_for_path(str(start)))
        dialog.select_folder(self, None, self._on_folder_chosen)

    def _on_folder_chosen(self, dialog: Gtk.FileDialog, result) -> None:
        try:
            gfile = dialog.select_folder_finish(result)
        except GLib.Error:
            return
        path = gfile.get_path() if gfile is not None else None
        if path:
            self.load_folder(Path(path))

    def _on_open_clicked(self, _button: Gtk.Button) -> None:
        self.choose_folder()

    def go(self, delta: int) -> None:
        new_index = self.index + delta
        if 0 <= new_index < len(self.images):
            self.index = new_index
            self._show_current()
