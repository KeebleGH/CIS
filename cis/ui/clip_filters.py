"""CLIP destination folder filters."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gio, GLib, Gtk

from ..core import is_within, resolve_path
from ..preferences import Settings

class _ClipFiltersMixin:
    """CLIP destination folder filters.

    Filters decide which destination folders CLIP may scan and suggest;
    the source image is never filtered.
    """

    @staticmethod
    def _resolved_folder_list(values) -> list[Path]:
        """Resolve stored folder strings, skipping unusable entries."""

        folders: list[Path] = []
        for value in values or ():
            try:
                folders.append(resolve_path(Path(value)))
            except TypeError:
                continue
        return folders

    def _clip_folder_filters(self) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        """Return the resolved excluded and included destination folders.

        The filters are destination-only: they decide which destination
        folders CLIP may scan, suggest and cache.  The query image and the
        upcoming source images are always embedded, never filtered.
        """

        settings = getattr(self, "_settings", None) or Settings()
        excluded = tuple(
            self._resolved_folder_list(settings.clip_exclude_folders)
        )
        included = tuple(
            self._resolved_folder_list(settings.clip_include_folders)
        )
        return excluded, included

    @staticmethod
    def _clip_folder_blocked(
        folder: Path,
        excluded: tuple[Path, ...],
        included: tuple[Path, ...],
    ) -> bool:
        """True when a destination *folder* is excluded without an override."""

        folder = resolve_path(Path(folder))
        if not any(is_within(folder, root) for root in excluded):
            return False
        return not any(is_within(folder, root) for root in included)

    @classmethod
    def _clip_destination_scannable(
        cls,
        folder: Path,
        excluded: tuple[Path, ...],
        included: tuple[Path, ...],
    ) -> bool:
        """True when a destination still has an allowed subtree to scan.

        A destination is dropped only when it is blocked and no included
        folder below it re-enables part of its tree.
        """

        if not cls._clip_folder_blocked(folder, excluded, included):
            return True
        resolved = resolve_path(Path(folder))
        return any(is_within(root, resolved) for root in included)

    def _clip_scan_destinations(
        self,
    ) -> tuple[tuple[Path, ...], tuple[Path, ...], tuple[Path, ...]]:
        """Return the scannable destinations and the destination filters."""

        excluded, included = self._clip_folder_filters()
        folders = tuple(
            folder
            for folder in getattr(self, "_dest_folders", ())
            if self._clip_destination_scannable(
                folder, excluded, included
            )
        )
        return folders, excluded, included

    def _clip_destination_is_blocked(self, folder: Path) -> bool:
        """True when *folder* is inside the effective blocked destination set."""

        excluded, included = self._clip_folder_filters()
        return self._clip_folder_blocked(folder, excluded, included)

    @staticmethod
    def _clip_filter_attribute(kind: str) -> str:
        if kind == "exclude":
            return "clip_exclude_folders"
        if kind == "include":
            return "clip_include_folders"
        raise ValueError(f"Unknown folder filter kind: {kind!r}")

    @staticmethod
    def _clip_blocked_folders_grew(
        before: tuple[tuple[Path, ...], tuple[Path, ...]],
        after: tuple[tuple[Path, ...], tuple[Path, ...]],
    ) -> bool:
        """True when the effective blocked set gained any path.

        Adding an exclusion can grow it, and so can removing an inclusion
        that was the only thing allowing a subtree under an exclusion.
        Removing an exclusion usually shrinks it, but the cascade also
        removes that exclusion's exceptions: if another overlapping
        exclusion still covers a removed exception, it becomes blocked.
        """

        old_excluded, old_included = before
        new_excluded, new_included = after
        for folder in new_excluded:
            if any(is_within(folder, root) for root in new_included):
                continue
            if any(is_within(folder, root) for root in old_excluded):
                # The root was already blocked, but an old inclusion may
                # have re-enabled it (possibly as its ancestor).
                if any(
                    is_within(folder, root) for root in old_included
                ):
                    return True
                continue
            return True
        for folder in old_included:
            if any(is_within(folder, root) for root in new_included):
                continue
            if any(is_within(folder, root) for root in new_excluded):
                return True
        return False

    def _clip_filter_busy(self) -> bool:
        """True while a filter mutation or another CLIP job is running."""

        return bool(
            getattr(self, "_clip_maintenance_running", False)
            or self._clip_destructive_active()
        )

    def _set_clip_filter_folders(self, kind: str, values) -> None:
        """Store one filter list and save it."""

        attribute = self._clip_filter_attribute(kind)
        folders = tuple(values)
        if attribute == "clip_exclude_folders":
            self._settings = replace(
                self._settings, clip_exclude_folders=folders
            )
        else:
            self._settings = replace(
                self._settings, clip_include_folders=folders
            )
        self._save_preferences()
        self._rebuild_clip_folder_filters()

    def _rebuild_clip_folder_filters(self) -> None:
        """Rebuild the folder-filter rows from the persisted lists."""

        excluded, included = self._clip_folder_filters()
        self._update_clip_folder_filters_row(excluded)

        group = getattr(self, "_clip_folder_filters_group", None)
        if group is None:
            return
        if getattr(self, "_clip_folder_filter_rows_group", None) is group:
            for row in getattr(self, "_clip_folder_filter_rows", ()):
                group.remove(row)

        rows = []
        action_rows = []
        home = self._resolved_home()
        add_row = self._make_clip_action_row(
            "Exclude folder…",
            "Block a destination folder from CLIP scanning and suggestions.",
            lambda: self._choose_clip_filter_folder("exclude"),
        )
        action_rows.append(add_row)
        rows.append(add_row)
        group.add(add_row)

        if not excluded:
            empty = Adw.ActionRow(title="No folders excluded")
            empty.set_activatable(False)
            empty.add_css_class("dim-label")
            rows.append(empty)
            group.add(empty)

        exception_groups = {}
        for candidate in included:
            parent_index = None
            parent_depth = -1
            for index, folder in enumerate(excluded):
                # Both lists are resolved; never show an include that equals
                # its exclusion as that exclusion's own child.
                if candidate == folder or not is_within(candidate, folder):
                    continue
                depth = len(folder.parts)
                if depth > parent_depth:
                    parent_index = index
                    parent_depth = depth
            if parent_index is not None:
                exception_groups.setdefault(parent_index, []).append(
                    candidate
                )

        for index, folder in enumerate(excluded):
            title = folder.name or str(folder)
            row = Adw.ActionRow(
                title=title,
                subtitle=self._shorten_home(str(folder), home),
            )
            row.set_activatable(False)

            tooltip = f"Except a subfolder of {title}"
            except_button = Gtk.Button(label="+ Except")
            except_button.add_css_class("flat")
            except_button.set_tooltip_text(tooltip)
            self._set_accessible_label(except_button, tooltip)
            except_button.connect(
                "clicked",
                lambda _button, target=folder: self._choose_clip_exception_folder(
                    target
                ),
            )
            row.add_suffix(except_button)
            row.add_suffix(
                self._make_clip_filter_remove_button(
                    f"Stop excluding {folder}",
                    lambda target=folder: self._remove_clip_filter_folder(
                        "exclude", target
                    ),
                )
            )
            action_rows.append(row)
            rows.append(row)
            group.add(row)

            for candidate in exception_groups.get(index, ()):
                candidate_title = candidate.name or str(candidate)
                child_row = Adw.ActionRow(
                    title=candidate_title,
                    subtitle=self._shorten_home(str(candidate), home),
                )
                child_row.set_activatable(False)
                spacer = Gtk.Box()
                spacer.set_size_request(14, -1)
                child_row.add_prefix(spacer)
                child_row.add_suffix(
                    self._make_clip_filter_remove_button(
                        f"Stop excepting {candidate}",
                        lambda target=candidate: self._remove_clip_filter_folder(
                            "include", target
                        ),
                    )
                )
                action_rows.append(child_row)
                rows.append(child_row)
                group.add(child_row)

        self._clip_folder_filter_rows = rows
        self._clip_folder_filter_rows_group = group
        self._clip_filter_action_rows = action_rows
        sensitive = not bool(
            getattr(self, "_clip_maintenance_running", False)
        )
        for row in action_rows:
            row.set_sensitive(sensitive)

    def _update_clip_folder_filters_row(
        self, excluded: tuple[Path, ...]
    ) -> None:
        row = getattr(self, "_clip_folder_filters_row", None)
        if row is None:
            return
        count = len(excluded)
        if count == 0:
            row.set_subtitle("No folders excluded")
        elif count == 1:
            row.set_subtitle("1 folder excluded")
        else:
            row.set_subtitle(f"{count} folders excluded")

    @staticmethod
    def _resolved_home() -> str:
        """Return the resolved home directory, or an empty string."""

        try:
            return str(resolve_path(Path.home())).rstrip("/")
        except (OSError, RuntimeError, ValueError):
            return ""

    @staticmethod
    def _shorten_home(path_str: str, home: str | None = None) -> str:
        """Replace a resolved leading home directory with ``~``."""

        if home is None:
            home = _ClipFiltersMixin._resolved_home()
        if not home:
            return path_str
        if path_str == home:
            return "~"
        prefix = home + "/"
        if path_str.startswith(prefix):
            return "~/" + path_str[len(prefix):]
        return path_str

    @staticmethod
    def _make_clip_filter_remove_button(
        tooltip: str, handler
    ) -> Gtk.Button:
        button = Gtk.Button(icon_name="user-trash-symbolic")
        button.add_css_class("flat")
        button.add_css_class("error")
        button.set_tooltip_text(tooltip)
        try:
            button.update_property(
                [Gtk.AccessibleProperty.LABEL], [tooltip]
            )
        except (AttributeError, TypeError):
            pass
        button.connect("clicked", lambda _button: handler())
        return button

    def _choose_clip_exception_folder(self, excluded: Path) -> None:
        excluded = resolve_path(Path(excluded))
        name = excluded.name or str(excluded)
        dialog = Gtk.FileDialog(
            title=f"Choose a subfolder to except in {name}", modal=True
        )
        dialog.set_initial_folder(Gio.File.new_for_path(str(excluded)))
        dialog.select_folder(
            self,
            None,
            lambda dialog, result: self._on_clip_exception_folder_chosen(
                excluded, dialog, result
            ),
        )

    def _on_clip_exception_folder_chosen(
        self, excluded: Path, dialog: Gtk.FileDialog, result
    ) -> None:
        try:
            gfile = dialog.select_folder_finish(result)
        except GLib.Error:
            return
        path = gfile.get_path() if gfile is not None else None
        if not path:
            return
        excluded = resolve_path(Path(excluded))
        chosen = resolve_path(Path(path).expanduser())
        if chosen == excluded or not is_within(chosen, excluded):
            name = excluded.name or str(excluded)
            self._toast(f"Choose a folder inside {name}")
            return
        self._add_clip_filter_folder("include", chosen)

    def _choose_clip_filter_folder(self, kind: str) -> None:
        self._clip_filter_attribute(kind)
        label = "excluded" if kind == "exclude" else "included"
        dialog = Gtk.FileDialog(
            title=f"Choose a folder to be {label}", modal=True
        )
        start = self.dest_root or (
            self.folder.parent if self.folder is not None else None
        )
        if start is not None:
            dialog.set_initial_folder(Gio.File.new_for_path(str(start)))
        dialog.select_folder(
            self,
            None,
            lambda dialog, result: self._on_clip_filter_folder_chosen(
                kind, dialog, result
            ),
        )

    def _on_clip_filter_folder_chosen(
        self, kind: str, dialog: Gtk.FileDialog, result
    ) -> None:
        try:
            gfile = dialog.select_folder_finish(result)
        except GLib.Error:
            return
        path = gfile.get_path() if gfile is not None else None
        if path:
            self._add_clip_filter_folder(kind, Path(path))

    def _add_clip_filter_folder(self, kind: str, folder: Path) -> None:
        """Add *folder* to one filter list, then rescan what CLIP may see."""

        if self._clip_filter_busy():
            self._toast("Wait for CLIP maintenance to finish.")
            return
        attribute = self._clip_filter_attribute(kind)
        try:
            folder = resolve_path(Path(folder).expanduser())
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self._toast(f"Can't use that folder: {exc}")
            return
        current = list(getattr(self._settings, attribute, ()))
        target = str(folder)
        known = {
            str(resolve_path(Path(value))) for value in current
        }
        included = []
        exceptions = []
        if kind == "exclude":
            included = list(
                getattr(self._settings, "clip_include_folders", ())
            )
            exceptions = [
                value
                for value in included
                if str(resolve_path(Path(value))) != target
            ]
        has_equal_exception = len(exceptions) != len(included)

        if target in known and not (
            kind == "exclude" and has_equal_exception
        ):
            label = "excluded" if kind == "exclude" else "included"
            self._toast(f"Already in the {label} folders.")
            return

        before = self._clip_folder_filters()
        if kind == "exclude":
            excluded = (
                current if target in known else current + [target]
            )
            self._settings = replace(
                self._settings,
                clip_exclude_folders=tuple(excluded),
                clip_include_folders=tuple(exceptions),
            )
            self._save_preferences()
            self._rebuild_clip_folder_filters()
        else:
            self._set_clip_filter_folders(kind, current + [target])
        after = self._clip_folder_filters()
        if self._clip_blocked_folders_grew(before, after):
            self._purge_clip_blocked_cache()
        else:
            self.refresh_files()

    def _remove_clip_filter_folder(
        self, kind: str, folder: Path
    ) -> None:
        """Remove *folder* from one filter list and rescan.

        Removing an exclusion also removes every exception nested under it
        in the same settings update.
        """

        if self._clip_filter_busy():
            self._toast("Wait for CLIP maintenance to finish.")
            return
        attribute = self._clip_filter_attribute(kind)
        resolved = resolve_path(Path(folder))
        target = str(resolved)
        current = list(getattr(self._settings, attribute, ()))
        values = [
            value
            for value in current
            if str(resolve_path(Path(value))) != target
        ]
        if len(values) == len(current):
            return
        before = self._clip_folder_filters()
        if kind == "exclude":
            included = list(
                getattr(self._settings, "clip_include_folders", ())
            )
            exceptions = [
                value
                for value in included
                if not is_within(resolve_path(Path(value)), resolved)
            ]
            self._settings = replace(
                self._settings,
                clip_exclude_folders=tuple(values),
                clip_include_folders=tuple(exceptions),
            )
            self._save_preferences()
            self._rebuild_clip_folder_filters()
        else:
            self._set_clip_filter_folders(kind, values)
        after = self._clip_folder_filters()
        if self._clip_blocked_folders_grew(before, after):
            self._purge_clip_blocked_cache()
        else:
            self.refresh_files()

    def _purge_clip_blocked_cache(self) -> None:
        """Delete cached embeddings inside the current exclusions in a worker."""

        suggestions = getattr(self, "_suggestions", None)
        remove = getattr(suggestions, "remove_blocked_folders", None)
        if not callable(remove):
            self.refresh_files()
            return
        excluded, included = self._clip_folder_filters()

        def work():
            if included:
                return remove(excluded, included_folders=included)
            return remove(excluded)

        def done(_result) -> None:
            # _finish_clip_maintenance() has already cleared the busy flags,
            # so refresh_files() is allowed to start the promised rescan.
            self.refresh_files()

        def on_error(_error: str) -> None:
            # The purge already stopped the scan and cleared the request, so
            # a failed deletion must still bring suggestions back.
            self.refresh_files()

        self._start_clip_maintenance(
            "Couldn't update the embedding cache",
            work,
            done,
            destructive=True,
            on_error=on_error,
        )
