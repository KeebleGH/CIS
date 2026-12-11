"""Main window: preview one image and move it into a destination folder."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gdk, Gio, GLib, GObject, Gtk, Pango

from . import ml_env
from .breadcrumb import BreadcrumbBar
from .click_dispatch import HeldClickDispatcher
from .core import (
    APP_DISPLAY_NAME,
    MoveRecord,
    create_folder,
    find_folders,
    find_folders_recursive,
    find_images,
    is_within,
    matches_query,
    move_image,
    resolve_path,
    undo_move,
    validate_folder_name,
)
from .dest_tree import DestTreePanel
from .model_catalog import human_size
from .preferences import Settings, load_settings, save_settings
from .source_tree import SourceTreePanel
from .suggestions import (
    PHASE_ERROR,
    PHASE_LOADING_MODEL,
    PHASE_MODEL_MISSING,
    PHASE_QUERY_ERROR,
    PHASE_READY,
    PHASE_RUNTIME_MISSING,
    PHASE_SCANNING,
    REMOVE_MODEL_BUSY,
    REMOVE_MODEL_REMOVED,
    SUGGESTION_LIMIT,
    SuggestionController,
    SuggestionMatch,
    SuggestionUpdate,
)

_CLIP_DIALOG_WIDTH = 560

_CSS = b"""
.image-well {
    background-color: #1b1b1d;
}
.bottom-bar {
    padding: 10px 14px;
}
.filename {
    font-weight: bold;
}
.counter {
    opacity: 0.65;
}
.sidebar {
    border-left: 1px solid alpha(currentColor, 0.12);
    padding: 14px;
}
.sidebar-title {
    font-weight: bold;
}
.crumb {
    padding: 2px 5px;
    border-radius: 6px;
}
.crumb:hover {
    background-color: alpha(currentColor, 0.12);
    box-shadow: inset 0 -1px alpha(currentColor, 0.45);
}
.breadcrumb-separator {
    opacity: 0.5;
}
.dest-button {
    padding: 7px 9px;
    border-radius: 7px;
}
.suggestion-button {
    padding: 5px 7px;
}
.suggestion-rank {
    font-weight: bold;
    opacity: 0.7;
    min-width: 18px;
}
.suggestion-score {
    opacity: 0.7;
    font-feature-settings: "tnum";
}
.suggestion-parent {
    font-size: 0.85em;
    opacity: 0.65;
}
"""


class MainWindow(Adw.ApplicationWindow):
    def __init__(
        self,
        application: Adw.Application,
        initial_folder: Path | None = None,
    ) -> None:
        super().__init__(
            application=application,
            title=APP_DISPLAY_NAME,
            default_width=1200,
            default_height=800,
        )
        self.folder: Path | None = None
        self.images: list[Path] = []
        self.index = 0
        self.sorted_count = 0
        self.dest_root: Path | None = None
        self._dest_root_auto = True
        self._dest_folders: list[Path] = []
        self._dest_folders_deep: list[Path] = []
        self._dest_error: str | None = None
        self._undo_stack: list[MoveRecord] = []

        self._closed = False
        self._suggestions: SuggestionController | None = None
        self._suggestion_timer_id: int | None = None
        self._suggestion_folders: list[Path] = []
        self._suggestion_action_mode: str | None = None
        self._last_suggestion_update: SuggestionUpdate | None = None
        self._suggestion_min_sequence = 0
        self._clip_maintenance_running = False
        self._clip_destructive_running = False
        self._cache_stats = None
        self._cache_stats_error = None
        self._cache_stats_request_id = 0

        # Load preferences before building the UI so the folder filters are
        # available from the first frame (and old files are read tolerantly).
        self._load_preferences()

        self._build_ui()
        self._install_css()

        self._suggestions = SuggestionController(
            on_update=self._queue_suggestion_update
        )
        self._refresh_clip_dialog()
        self._request_cache_stats()
        self.connect("close-request", self._on_close_request)
        self.connect("destroy", self._on_destroy)

        self._restore_last_folders(initial_folder)

    # -- Preferences ------------------------------------------------------

    def _load_preferences(self) -> None:
        """Load persisted settings, falling back to defaults on failure."""

        try:
            settings = load_settings()
        except Exception as exc:  # noqa: BLE001 - preferences are optional
            ml_env.log(f"cannot load settings: {exc}")
            settings = Settings()
        self._settings = settings

    def _save_preferences(self) -> None:
        """Persist settings, logging failures instead of raising."""

        try:
            save_settings(self._settings)
        except Exception as exc:  # noqa: BLE001 - preferences are optional
            ml_env.log(f"cannot save settings: {exc}")

    def _restore_last_folders(self, initial_folder: Path | None) -> None:
        """Open the previous session's source and destination folders."""

        def usable(value: str | None) -> Path | None:
            # Persisted folders are already absolute and resolved.  Do not
            # expand "~" here: a hand-edited value such as "~nosuchuser/x"
            # makes expanduser() raise before the is_dir() guard can skip it.
            if not value:
                return None
            try:
                path = Path(value)
                return path if path.is_dir() else None
            except (OSError, RuntimeError, ValueError):
                return None

        # Snapshot the destination before loading the source: loading may
        # clear it when the on-screen destination is automatic.
        saved_dest = usable(self._settings.last_dest_folder)
        if initial_folder is not None:
            self.load_folder(initial_folder)
        else:
            saved_source = usable(self._settings.last_source_folder)
            if saved_source is not None:
                self.load_folder(saved_source)

        if self.folder is None or saved_dest is None:
            return

        self._apply_dest_root(saved_dest, from_user=True)

    # -- UI ---------------------------------------------------------------

    def _build_ui(self) -> None:
        self.toast_overlay = Adw.ToastOverlay()
        self.set_content(self.toast_overlay)

        toolbar = Adw.ToolbarView()
        self.toast_overlay.set_child(toolbar)

        self.title_widget = Adw.WindowTitle(
            title=APP_DISPLAY_NAME,
            subtitle="Open a folder to get started",
        )
        header = Adw.HeaderBar()
        header.set_title_widget(self.title_widget)

        self.source_toggle = Gtk.ToggleButton()
        self.source_toggle.set_icon_name("sidebar-show-symbolic")
        self.source_toggle.set_active(True)
        self.source_toggle.set_tooltip_text("Toggle source folders")
        self._set_accessible_label(
            self.source_toggle, "Toggle source folders"
        )
        header.pack_start(self.source_toggle)
        toolbar.add_top_bar(header)

        self.split_view = Adw.OverlaySplitView()
        self.split_view.set_sidebar_position(Gtk.PackType.START)
        self.split_view.set_min_sidebar_width(220)
        self.split_view.set_max_sidebar_width(360)
        self.split_view.set_show_sidebar(True)
        toolbar.set_content(self.split_view)

        self._build_clip_dialog()
        self._build_source_tree()
        self.split_view.set_sidebar(self.source_tree)
        self._sidebar_binding = self.source_toggle.bind_property(
            "active",
            self.split_view,
            "show-sidebar",
            GObject.BindingFlags.BIDIRECTIONAL
            | GObject.BindingFlags.SYNC_CREATE,
        )

        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        body.set_hexpand(True)
        body.set_vexpand(True)
        self.split_view.set_content(body)

        self.stack = Gtk.Stack()
        self.stack.set_hexpand(True)
        self.stack.set_vexpand(True)
        self.stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        self.stack.set_transition_duration(120)
        body.append(self.stack)

        self._build_empty_page()
        self._build_viewer_page()
        self.stack.set_visible_child_name("empty")

        self._build_sidebar()
        body.append(self.sidebar)
        self.sidebar.set_visible(False)

        toolbar.add_bottom_bar(self._build_bottom_bar())

        controller = Gtk.EventControllerKey()
        controller.connect("key-pressed", self._on_key_pressed)
        self.add_controller(controller)

        click_controller = Gtk.GestureClick()
        click_controller.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        click_controller.connect("pressed", self._on_window_pressed)
        self.add_controller(click_controller)

    def _build_source_tree(self) -> None:
        self.source_tree = SourceTreePanel(
            on_folder_activated=self._open_source_folder,
            on_browse=self.choose_folder,
            on_error=self._toast,
        )

    def _build_bottom_bar(self) -> Gtk.Box:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        bar.add_css_class("bottom-bar")
        bar.set_halign(Gtk.Align.START)

        self.clip_button = Gtk.Button(icon_name="emblem-system-symbolic")
        self.clip_button.add_css_class("flat")
        self.clip_button.set_tooltip_text("CLIP settings")
        self._set_accessible_label(self.clip_button, "CLIP settings")
        self.clip_button.connect("clicked", self._on_clip_clicked)

        self.rescan_button = Gtk.Button(icon_name="system-search-symbolic")
        self.rescan_button.add_css_class("flat")
        self.rescan_button.set_tooltip_text("Rescan files (Ctrl+R)")
        self._set_accessible_label(
            self.rescan_button, "Rescan files (Ctrl+R)"
        )
        self.rescan_button.connect("clicked", self._on_rescan_clicked)

        bar.append(self.clip_button)
        bar.append(self.rescan_button)
        return bar

    @staticmethod
    def _set_accessible_label(widget: Gtk.Widget, text: str) -> None:
        try:
            widget.update_property(
                [Gtk.AccessibleProperty.LABEL], [text]
            )
        except (AttributeError, TypeError):
            pass

    def _on_rescan_clicked(self, _button: Gtk.Button) -> None:
        self.refresh_files()

    def _open_source_folder(self, folder: Path) -> None:
        """Open a folder picked in the source tree, keeping the current
        position when it is already open."""

        if self.folder is not None and self.images:
            if resolve_path(folder) == resolve_path(self.folder):
                source_tree = getattr(self, "source_tree", None)
                if source_tree is not None:
                    source_tree.reveal(folder)
                return
        self.load_folder(folder)

    @staticmethod
    def _require_clip_dialog_support() -> None:
        if getattr(Adw, "Dialog", None) is None:
            raise RuntimeError(
                "The CLIP dialog requires libadwaita 1.5 or newer. "
                "Please upgrade libadwaita to use this version of fanart-sort."
            )

    def _build_clip_dialog(self) -> None:
        self._require_clip_dialog_support()
        dialog = Adw.Dialog(title="CLIP")
        self._clip_dialog = dialog

        toolbar = Adw.ToolbarView()
        header = Adw.HeaderBar()
        header.set_title_widget(Adw.WindowTitle(title="CLIP"))
        toolbar.add_top_bar(header)

        page = Adw.PreferencesPage()
        toolbar.set_content(page)
        self._clip_toolbar = toolbar
        self._clip_page = page

        suggestions = Adw.PreferencesGroup(title="Suggestions")
        self._clip_rescan_row = self._make_clip_action_row(
            "Rescan files",
            "Refresh source and destination folders; cached embeddings "
            "are reused.",
            self.refresh_files,
            suffix_text="Ctrl+R",
        )
        suggestions.add(self._clip_rescan_row)

        self._clip_delete_rescan_row = self._make_clip_action_row(
            "Delete and rescan…",
            "Delete cached embeddings, then reload source and destination "
            "folders.",
            self._on_delete_cache_and_rescan_clicked,
            destructive=True,
        )
        suggestions.add(self._clip_delete_rescan_row)

        self._clip_clear_row = self._make_clip_action_row(
            "Delete cache…",
            "Delete cached embeddings after confirmation.",
            self._on_clear_cache_clicked,
            destructive=True,
        )
        suggestions.add(self._clip_clear_row)
        page.add(suggestions)

        self._clip_folder_filters_row = self._make_clip_action_row(
            "Folder filters",
            "No folders excluded",
            self._show_clip_folder_filters,
        )
        filters_group = Adw.PreferencesGroup()
        filters_group.add(self._clip_folder_filters_row)
        page.add(filters_group)

        model = Adw.PreferencesGroup(title="Model settings")
        self._clip_model_status_row = Adw.ActionRow(
            title="CLIP model", subtitle="…"
        )
        self._clip_model_status_row.set_activatable(False)
        model.add(self._clip_model_status_row)

        self._clip_download_row = self._make_clip_action_row(
            "Download CLIP model",
            "89.1 MB",
            self._on_download_model_clicked,
        )
        model.add(self._clip_download_row)

        self._clip_progress_row = self._build_clip_download_progress_row()
        self._clip_progress_row.set_visible(False)
        model.add(self._clip_progress_row)

        self._clip_remove_row = self._make_clip_action_row(
            "Remove CLIP model…",
            "Delete the installed model after confirmation.",
            self._on_remove_model_clicked,
            destructive=True,
        )
        model.add(self._clip_remove_row)

        self._clip_verify_row = self._make_clip_action_row(
            "Verify model files",
            "Check the installed files with SHA-256.",
            self._on_verify_model_clicked,
        )
        model.add(self._clip_verify_row)

        self._clip_model_folder_row = self._make_clip_action_row(
            "Model folder",
            "Open the CLIP model directory.",
            self._on_open_model_folder_clicked,
        )
        model.add(self._clip_model_folder_row)
        page.add(model)

        cache = Adw.PreferencesGroup(title="Cache settings")
        self._clip_cache_status_row = Adw.ActionRow(
            title="Embedding cache", subtitle="…"
        )
        self._clip_cache_status_row.set_activatable(False)
        cache.add(self._clip_cache_status_row)

        self._clip_prune_row = self._make_clip_action_row(
            "Prune stale entries",
            "Remove embeddings for files that disappeared or changed.",
            self._on_prune_cache_clicked,
        )
        cache.add(self._clip_prune_row)

        self._clip_cache_folder_row = self._make_clip_action_row(
            "Embedding cache folder",
            "Open the embedding cache directory.",
            self._on_open_cache_folder_clicked,
        )
        cache.add(self._clip_cache_folder_row)
        page.add(cache)

        navigation = Adw.NavigationView()
        main_page = Adw.NavigationPage(child=toolbar, title="CLIP")
        main_page.set_tag("main")
        navigation.push(main_page)
        self._clip_navigation = navigation
        self._clip_folder_filters_page = (
            self._build_clip_folder_filters_page()
        )

        self._clip_toast_overlay = Adw.ToastOverlay()
        self._clip_toast_overlay.set_child(navigation)
        dialog.set_child(self._clip_toast_overlay)

        self._apply_clip_dialog_geometry(dialog, toolbar)

    def _build_clip_folder_filters_page(self) -> Adw.NavigationPage:
        """Build the folder-filter subpage and populate its rows."""

        toolbar = Adw.ToolbarView()
        header = Adw.HeaderBar()
        header.set_title_widget(Adw.WindowTitle(title="Folder filters"))
        toolbar.add_top_bar(header)

        page = Adw.PreferencesPage()
        toolbar.set_content(page)

        group = Adw.PreferencesGroup(title="Folder filters")
        group.set_description(
            "CLIP skips these folders when scanning and suggesting."
        )
        self._clip_folder_filters_group = group
        page.add(group)
        self._rebuild_clip_folder_filters()

        navigation_page = Adw.NavigationPage(
            child=toolbar, title="Folder filters"
        )
        navigation_page.set_tag("folder-filters")
        return navigation_page

    def _show_clip_folder_filters(self) -> None:
        navigation = getattr(self, "_clip_navigation", None)
        page = getattr(self, "_clip_folder_filters_page", None)
        if navigation is None or page is None:
            return
        self._rebuild_clip_folder_filters()
        visible = getattr(navigation, "get_visible_page", None)
        if callable(visible) and visible() is page:
            return
        stack = getattr(navigation, "get_navigation_stack", None)
        if callable(stack) and any(
            candidate is page for candidate in stack()
        ):
            return
        navigation.push(page)

    @staticmethod
    def _apply_clip_dialog_geometry(dialog, toolbar) -> None:
        dialog.set_content_width(_CLIP_DIALOG_WIDTH)
        height = toolbar.measure(
            Gtk.Orientation.VERTICAL, _CLIP_DIALOG_WIDTH
        )[1]
        dialog.set_content_height(height)

    def _sync_clip_dialog_height(self) -> bool:
        toolbar = getattr(self, "_clip_toolbar", None)
        dialog = getattr(self, "_clip_dialog", None)
        if toolbar is not None and dialog is not None:
            height = toolbar.measure(
                Gtk.Orientation.VERTICAL, _CLIP_DIALOG_WIDTH
            )[1]
            dialog.set_content_height(height)
        return False

    @staticmethod
    def _make_clip_action_row(
        title: str,
        subtitle: str,
        handler,
        *,
        suffix_text: str | None = None,
        destructive: bool = False,
    ) -> Adw.ActionRow:
        row = Adw.ActionRow(title=title, subtitle=subtitle)
        row.set_activatable(True)
        row.connect("activated", lambda _row: handler())
        if suffix_text is not None:
            label = Gtk.Label(label=suffix_text)
            label.add_css_class("caption")
            label.add_css_class("dim-label")
            row.add_suffix(label)
        icon = Gtk.Image.new_from_icon_name(
            "user-trash-symbolic" if destructive else "go-next-symbolic"
        )
        icon.add_css_class("dim-label")
        if destructive:
            icon.add_css_class("error")
        row.add_suffix(icon)
        return row

    # -- CLIP folder filters ----------------------------------------------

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
            home = MainWindow._resolved_home()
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
        MainWindow._set_accessible_label(button, tooltip)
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

    def _build_clip_download_progress_row(self) -> Adw.ActionRow:
        row = Adw.ActionRow(title="Downloading CLIP model")
        row.set_activatable(False)
        row.set_subtitle("")

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        box.set_size_request(190, -1)

        labels = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._clip_download_percent_label = Gtk.Label(xalign=0.0)
        self._clip_download_percent_label.add_css_class("caption")
        self._clip_download_percent_label.set_hexpand(True)
        self._clip_download_speed_label = Gtk.Label(xalign=1.0)
        self._clip_download_speed_label.add_css_class("caption")
        self._clip_download_speed_label.add_css_class("dim-label")
        labels.append(self._clip_download_percent_label)
        labels.append(self._clip_download_speed_label)

        self._clip_download_progress = Gtk.ProgressBar()
        self._clip_download_progress.set_hexpand(True)
        box.append(labels)
        box.append(self._clip_download_progress)

        self._clip_cancel_download_button = Gtk.Button(label="Cancel")
        self._clip_cancel_download_button.add_css_class("flat")
        self._clip_cancel_download_button.add_css_class("destructive-action")
        self._clip_cancel_download_button.set_halign(Gtk.Align.END)
        self._clip_cancel_download_button.connect(
            "clicked", self._on_clip_cancel_download_clicked
        )

        row.add_suffix(box)
        # Keep the progress row at the same height as the download row it
        # replaces, so showing it cannot add a download-only scrollbar.
        row.add_suffix(self._clip_cancel_download_button)
        return row

    def _on_clip_cancel_download_clicked(self, _button: Gtk.Button) -> None:
        self._cancel_suggestion_download()

    def _on_clip_clicked(self, _button: Gtk.Button) -> None:
        self._refresh_clip_dialog()
        self._request_cache_stats()
        navigation = getattr(self, "_clip_navigation", None)
        if navigation is not None:
            navigation.pop_to_tag("main")
        self._clip_page.scroll_to_top()
        self._clip_dialog.present(self)
        # Some preference rows only reach their final height once the
        # dialog is mapped, so re-measure after the first layout pass.
        GLib.idle_add(self._sync_clip_dialog_height)

    def _refresh_clip_dialog(self) -> None:
        suggestions = getattr(self, "_suggestions", None)
        if suggestions is None or not hasattr(
            self, "_clip_model_status_row"
        ):
            return

        maintenance = bool(getattr(self, "_clip_maintenance_running", False))
        try:
            installed = suggestions.model_installed
        except Exception:  # noqa: BLE001 - a broken store still gets a dialog
            installed = False
        try:
            size_label = suggestions.model_size_label
        except Exception:  # noqa: BLE001 - defensive
            size_label = "89.1 MB"
        try:
            model_busy = suggestions.model_busy
        except Exception:  # noqa: BLE001 - defensive
            model_busy = False

        # Never walk the cache directory from a GTK callback.  Use the last
        # asynchronously collected snapshot; _request_cache_stats() refreshes
        # it from a worker thread.
        stats = getattr(self, "_cache_stats", None)
        cache_error = getattr(self, "_cache_stats_error", None)
        if stats is None:
            entries = 0
            size = 0
            cache_known = False
        else:
            entries = int(getattr(stats, "entries", 0) or 0)
            size = int(getattr(stats, "bytes", 0) or 0)
            cache_known = True

        self._clip_model_status_row.set_subtitle(
            f"Installed · {size_label}" if installed else "Not installed"
        )
        self._clip_download_row.set_subtitle(size_label)
        if cache_known:
            word = "entry" if entries == 1 else "entries"
            self._clip_cache_status_row.set_subtitle(
                f"{entries:,} {word} · {human_size(size)}"
            )
        elif cache_error:
            self._clip_cache_status_row.set_subtitle(
                "Couldn't read cache; actions are disabled."
            )
        else:
            self._clip_cache_status_row.set_subtitle("Reading cache…")

        has_cache_files = cache_known and (entries > 0 or size > 0)
        self._clip_rescan_row.set_sensitive(not maintenance)
        self._clip_download_row.set_sensitive(
            not maintenance and not installed and not model_busy
        )
        self._clip_remove_row.set_sensitive(
            not maintenance and installed and not model_busy
        )
        self._clip_verify_row.set_sensitive(
            not maintenance and installed and not model_busy
        )
        self._clip_model_folder_row.set_sensitive(not maintenance)
        delete_cache_sensitive = (
            not maintenance and not model_busy and has_cache_files
        )
        # "Delete and rescan" is still useful with an empty cache because it
        # rescans.  Only the cache snapshot failing (unknown state) or a busy
        # model/maintenance job should disable it.
        delete_rescan_sensitive = (
            not maintenance and not model_busy and cache_known
        )
        self._clip_clear_row.set_sensitive(delete_cache_sensitive)
        self._clip_delete_rescan_row.set_sensitive(delete_rescan_sensitive)
        self._clip_prune_row.set_sensitive(
            not maintenance and has_cache_files
        )
        self._clip_cache_folder_row.set_sensitive(not maintenance)
        for row in getattr(self, "_clip_filter_action_rows", ()):
            row.set_sensitive(not maintenance)
        folder_filters_row = getattr(
            self, "_clip_folder_filters_row", None
        )
        if folder_filters_row is not None:
            folder_filters_row.set_sensitive(not maintenance)

        self._refresh_clip_download_progress()

    def _refresh_clip_download_progress(self) -> None:
        suggestions = getattr(self, "_suggestions", None)
        last = suggestions.last_update if suggestions is not None else None
        downloading = (
            last is not None
            and last.phase == PHASE_LOADING_MODEL
            and last.download_total > 0
        )
        self._clip_progress_row.set_visible(downloading)
        # Keeping one row visible at a time keeps the dialog height stable
        # and avoids a download-only scrollbar.
        self._clip_download_row.set_visible(not downloading)
        self._clip_cancel_download_button.set_visible(downloading)
        if not downloading:
            return

        fraction = last.download_fraction
        if fraction is not None:
            self._clip_download_progress.set_fraction(fraction)
        percent = last.download_percent
        self._clip_download_percent_label.set_text(
            "…" if percent is None else f"{percent:.0f}%"
        )
        speed = last.download_speed
        self._clip_download_speed_label.set_text(
            "Calculating speed…"
            if speed is None
            else f"{human_size(speed)}/s"
        )
        self._clip_progress_row.set_subtitle(
            f"{human_size(last.downloaded)} of "
            f"{human_size(last.download_total)}"
        )

    def _request_cache_stats(self) -> None:
        suggestions = getattr(self, "_suggestions", None)
        if suggestions is None or getattr(self, "_closed", False):
            return
        self._cache_stats_error = None
        self._refresh_clip_dialog()
        self._cache_stats_request_id = (
            getattr(self, "_cache_stats_request_id", 0) + 1
        )
        request_id = self._cache_stats_request_id

        def worker() -> None:
            try:
                stats = suggestions.cache_stats()
            except Exception:  # noqa: BLE001 - keep the last known snapshot
                stats = None
            GLib.idle_add(self._apply_cache_stats, request_id, stats)

        threading.Thread(
            target=worker,
            name="fanart-sort-cache-stats",
            daemon=True,
        ).start()

    def _apply_cache_stats(self, request_id: int, stats) -> bool:
        if self._closed:
            return False
        if request_id != self._cache_stats_request_id:
            # A newer request was made while this one was running.
            return False
        if stats is None:
            self._cache_stats = None
            self._cache_stats_error = "couldn't read"
        else:
            self._cache_stats = stats
            self._cache_stats_error = None
        self._refresh_clip_dialog()
        return False

    def _invalidate_cache_stats(self) -> None:
        # Stale counts must not keep destructive actions enabled while a new
        # snapshot is pending.
        self._cache_stats = None
        self._cache_stats_error = None
        self._cache_stats_request_id = (
            getattr(self, "_cache_stats_request_id", 0) + 1
        )

    def _build_empty_page(self) -> None:
        self.empty_page = Adw.StatusPage(
            icon_name="folder-pictures-symbolic",
            title="Nothing to sort yet",
            description=(
                "Pick a folder in the left source tree, type a path into its "
                "box, or open a folder to preview the images inside."
            ),
        )
        empty_button = Gtk.Button(label="Open Folder…")
        empty_button.add_css_class("pill")
        empty_button.add_css_class("suggested-action")
        empty_button.set_halign(Gtk.Align.CENTER)
        empty_button.connect("clicked", self._on_open_clicked)
        self.empty_page.set_child(empty_button)
        self.stack.add_named(self.empty_page, "empty")

    def _build_viewer_page(self) -> None:
        viewer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        viewer.set_hexpand(True)
        viewer.set_vexpand(True)

        self.image_stack = Gtk.Stack()
        self.image_stack.set_hexpand(True)
        self.image_stack.set_vexpand(True)
        viewer.append(self.image_stack)

        well = Gtk.Box()
        well.add_css_class("image-well")
        well.set_hexpand(True)
        well.set_vexpand(True)

        self.picture = Gtk.Picture()
        self.picture.set_content_fit(Gtk.ContentFit.CONTAIN)
        self.picture.set_can_shrink(True)
        self.picture.set_hexpand(True)
        self.picture.set_vexpand(True)
        well.append(self.picture)
        self.image_stack.add_named(well, "picture")

        self.broken_page = Adw.StatusPage(
            icon_name="image-missing-symbolic",
            title="Can't preview this file",
            description="It may be corrupt or in an unsupported format.",
        )
        self.broken_name = Gtk.Label(wrap=True, justify=Gtk.Justification.CENTER)
        self.broken_name.add_css_class("title-4")
        self.broken_page.set_child(self.broken_name)
        self.image_stack.add_named(self.broken_page, "broken")

        self.image_stack.set_visible_child_name("picture")

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        bar.add_css_class("bottom-bar")

        self.filename_label = Gtk.Label(xalign=0.0)
        self.filename_label.set_hexpand(True)
        self.filename_label.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        self.filename_label.add_css_class("filename")

        self.counter_label = Gtk.Label()
        self.counter_label.add_css_class("counter")
        self.counter_label.set_tooltip_text("Use ← and → to browse")

        self.prev_button = Gtk.Button(icon_name="go-previous-symbolic")
        self.prev_button.set_tooltip_text("Previous image (←)")
        self.prev_button.add_css_class("flat")
        self.prev_button.connect("clicked", lambda _button: self.go(-1))

        self.next_button = Gtk.Button(icon_name="go-next-symbolic")
        self.next_button.set_tooltip_text("Next image (→)")
        self.next_button.add_css_class("flat")
        self.next_button.connect("clicked", lambda _button: self.go(1))

        bar.append(self.filename_label)
        bar.append(self.counter_label)
        bar.append(self.prev_button)
        bar.append(self.next_button)

        viewer.append(bar)
        self.stack.add_named(viewer, "viewer")

    def _build_sidebar(self) -> None:
        self.sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.sidebar.add_css_class("sidebar")
        self.sidebar.set_size_request(340, -1)
        self.sidebar.set_hexpand(False)
        self.sidebar.set_vexpand(True)

        dest_title = Gtk.Label(label="Destination folder", xalign=0.0)
        dest_title.add_css_class("sidebar-title")
        self.sidebar.append(dest_title)

        dest_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)

        self.dest_breadcrumb = BreadcrumbBar(
            on_crumb_activated=self._on_dest_crumb_activated,
            on_submit=self._on_dest_entry_activate,
            placeholder="/path/to/collection",
            edit_tooltip="Edit destination path (Ctrl+L)",
            tooltip="Click a folder to make it the destination",
        )
        self.dest_entry = self.dest_breadcrumb.entry
        self.dest_entry.connect("changed", self._on_dest_entry_changed)

        browse_button = Gtk.Button(icon_name="folder-open-symbolic")
        browse_button.add_css_class("flat")
        browse_button.set_tooltip_text("Choose a destination folder…")
        browse_button.connect("clicked", self._on_dest_browse_clicked)

        dest_row.append(self.dest_breadcrumb)
        dest_row.append(browse_button)
        self.sidebar.append(dest_row)

        self.sidebar.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        self._build_suggestions_section()

        self.sidebar.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        self.folder_search = Gtk.SearchEntry()
        self.folder_search.set_hexpand(True)
        self.folder_search.set_placeholder_text("Search or create a folder")
        self.folder_search.set_tooltip_text(
            "Filter the destination folders; with no match, Enter creates "
            "the typed folder and moves the current image into it"
        )
        self.folder_search.connect(
            "changed", self._on_folder_search_changed
        )
        self.folder_search.connect(
            "activate", self._on_folder_search_activate
        )
        self.sidebar.append(self.folder_search)

        folders_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        folders_label = Gtk.Label(label="Folders", xalign=0.0)
        folders_label.add_css_class("sidebar-title")
        folders_label.set_hexpand(True)
        self.folders_count = Gtk.Label(xalign=1.0)
        self.folders_count.add_css_class("dim-label")
        folders_header.append(folders_label)
        folders_header.append(self.folders_count)
        self.sidebar.append(folders_header)

        self.folder_stack = Gtk.Stack()
        self.folder_stack.set_hexpand(True)
        self.folder_stack.set_vexpand(True)
        self.folder_stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)

        self.dest_tree = DestTreePanel(
            on_folder_activated=self._move_to,
            on_folder_double_activated=self._on_dest_tree_double_activated,
        )
        self.folder_stack.add_named(self.dest_tree, "tree")

        self.folder_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        self.folder_box.set_valign(Gtk.Align.START)

        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_vexpand(True)
        scrolled.set_child(self.folder_box)
        self.folder_stack.add_named(scrolled, "list")

        self.folder_empty = Gtk.Label(wrap=True, xalign=0.5, yalign=0.0)
        self.folder_empty.add_css_class("dim-label")
        self.folder_stack.add_named(self.folder_empty, "empty")
        self.sidebar.append(self.folder_stack)

        self.skip_button = Gtk.Button()
        self.skip_button.set_child(
            Adw.ButtonContent(
                icon_name="go-next-symbolic",
                label="Skip",
            )
        )
        self.skip_button.set_tooltip_text("Skip this image (S)")
        self.skip_button.connect("clicked", lambda _button: self.skip())
        self.sidebar.append(self.skip_button)

        self.remove_button = Gtk.Button()
        self.remove_button.set_child(
            Adw.ButtonContent(
                icon_name="user-trash-symbolic",
                label="Remove Photo",
            )
        )
        self.remove_button.add_css_class("destructive-action")
        self.remove_button.set_tooltip_text(
            "Move this image to the trash and show the next image"
        )
        self.remove_button.connect(
            "clicked", lambda _button: self.remove_current()
        )
        self.sidebar.append(self.remove_button)

        self.undo_button = Gtk.Button()
        self.undo_button.set_child(
            Adw.ButtonContent(
                icon_name="edit-undo-symbolic",
                label="Undo",
            )
        )
        self.undo_button.set_tooltip_text("Undo the last move (Ctrl+Z)")
        self.undo_button.set_sensitive(False)
        self.undo_button.connect(
            "clicked", lambda _button: self.undo_last()
        )
        self.sidebar.append(self.undo_button)

        hint = Gtk.Label(
            label=(
                "Click a folder to move the current image there; "
                "double-click to sort inside it."
            ),
            xalign=0.0,
            wrap=True,
        )
        hint.add_css_class("caption")
        hint.add_css_class("dim-label")
        self.sidebar.append(hint)

        self._show_dest_tree_or_empty()

    def _build_suggestions_section(self) -> None:
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)

        title = Gtk.Label(label="Suggested folders", xalign=0.0)
        title.add_css_class("sidebar-title")
        title.set_hexpand(True)

        self.suggestion_spinner = Gtk.Spinner()
        self.suggestion_spinner.set_visible(False)

        header.append(title)
        header.append(self.suggestion_spinner)
        self.sidebar.append(header)

        self.suggestion_status = Gtk.Label(xalign=0.0, wrap=True)
        self.suggestion_status.add_css_class("caption")
        self.suggestion_status.add_css_class("dim-label")
        self.suggestion_status.set_text("Open a folder to get CLIP suggestions.")
        self.sidebar.append(self.suggestion_status)

        self.suggestion_box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL, spacing=2
        )
        self.suggestion_box.set_visible(False)
        self.sidebar.append(self.suggestion_box)

        self.suggestion_progress = Gtk.ProgressBar()
        self.suggestion_progress.set_visible(False)
        self.sidebar.append(self.suggestion_progress)

        action_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)

        self.suggestion_action_button = Gtk.Button()
        self.suggestion_action_button.add_css_class("flat")
        self.suggestion_action_button.set_visible(False)
        self.suggestion_action_button.connect(
            "clicked", self._on_suggestion_action_clicked
        )

        self.suggestion_cancel_button = Gtk.Button(label="Cancel")
        self.suggestion_cancel_button.add_css_class("flat")
        self.suggestion_cancel_button.set_visible(False)
        self.suggestion_cancel_button.connect(
            "clicked", lambda _button: self._cancel_suggestion_download()
        )

        action_row.append(self.suggestion_action_button)
        action_row.append(self.suggestion_cancel_button)
        self.sidebar.append(action_row)

    def _install_css(self) -> None:
        provider = Gtk.CssProvider()
        provider.load_from_data(_CSS)
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display,
                provider,
                Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
            )

    # -- Folder loading ---------------------------------------------------

    def load_folder(self, folder: Path) -> None:
        self._cancel_suggestions()
        folder = folder.expanduser()
        try:
            folder = folder.resolve()
        except (OSError, RuntimeError):
            folder = folder.absolute()

        try:
            images = find_images(folder)
        except OSError as exc:
            self.folder = None
            self.images = []
            self.index = 0
            self.sorted_count = 0
            self.sidebar.set_visible(False)
            self.set_title(APP_DISPLAY_NAME)
            self.title_widget.set_title(APP_DISPLAY_NAME)
            self.title_widget.set_subtitle("Open a folder to get started")
            self.empty_page.set_icon_name("dialog-warning-symbolic")
            self.empty_page.set_title("Can't open that folder")
            self.empty_page.set_description(GLib.markup_escape_text(str(exc)))
            self.stack.set_visible_child_name("empty")
            source_tree = getattr(self, "source_tree", None)
            if source_tree is not None:
                source_tree.set_current_folder(None)
            self._refresh_clip_dialog()
            return

        self.folder = folder
        self.images = images
        self.index = 0
        self.sorted_count = 0

        source_tree = getattr(self, "source_tree", None)
        if source_tree is not None:
            source_tree.set_current_folder(folder)

        name = folder.name or str(folder)
        self.set_title(f"{name} — {APP_DISPLAY_NAME}")
        self.title_widget.set_title(name)
        self.title_widget.set_subtitle(str(folder.parent))

        if self.folder_search.get_text():
            self.folder_search.set_text("")
        self._prepare_dest_root(folder)

        # Persist the pair the user is actually looking at.  An automatic
        # destination is recomputed from the source on the next start, so
        # clear any explicit destination left over from an earlier session.
        if self._dest_root_auto or self.dest_root is None:
            self._settings = replace(
                self._settings,
                last_source_folder=str(folder),
                last_dest_folder=None,
            )
        else:
            self._settings = replace(
                self._settings, last_source_folder=str(folder)
            )
        self._save_preferences()

        if not images:
            self.sidebar.set_visible(False)
            self.empty_page.set_icon_name("folder-pictures-symbolic")
            self.empty_page.set_title("No images in this folder")
            self.empty_page.set_description(
                GLib.markup_escape_text(
                    f"{folder} doesn't contain any supported images."
                )
            )
            self.stack.set_visible_child_name("empty")
            self._refresh_clip_dialog()
            return

        self.sidebar.set_visible(True)
        self.stack.set_visible_child_name("viewer")
        self._show_current()
        self._refresh_clip_dialog()

    def refresh_files(self) -> None:
        """Rescan the source and destination folders without losing place.

        The current image is kept by path when it still exists.  If it was
        moved or deleted outside the app, the nearest remaining image in the
        sorted list is selected instead of jumping back to the first one.
        """

        if self.folder is None:
            self._toast("Open a folder first.")
            return
        if getattr(self, "_clip_maintenance_running", False) or (
            self._clip_destructive_active()
        ):
            self._toast("Wait for CLIP maintenance to finish.")
            return

        old_index = self.index
        current = (
            self.images[old_index] if 0 <= old_index < len(self.images) else None
        )
        try:
            images = find_images(self.folder)
        except OSError as exc:
            self._show_error("Couldn't rescan the folder", str(exc))
            return

        self.images = images
        if not images:
            self.index = 0
            self._refresh_dest_folders()
            self._show_no_images()
            self._refresh_clip_dialog()
            return

        if current is not None:
            try:
                self.index = images.index(current)
            except ValueError:
                self.index = min(old_index, len(images) - 1)
        else:
            self.index = min(max(old_index, 0), len(images) - 1)

        self._refresh_dest_folders()
        self.sidebar.set_visible(True)
        self.stack.set_visible_child_name("viewer")
        self._show_current()
        self._refresh_clip_dialog()

    def _show_no_images(self) -> None:
        self._cancel_suggestions()
        self.sidebar.set_visible(False)
        self.empty_page.set_icon_name("folder-pictures-symbolic")
        self.empty_page.set_title("No images in this folder")
        self.empty_page.set_description(
            GLib.markup_escape_text(
                f"{self.folder} doesn't contain any supported images."
            )
        )
        self.stack.set_visible_child_name("empty")

    def _prepare_dest_root(self, source: Path) -> None:
        """Default the destination to the source's parent until the user
        chooses one explicitly."""

        if self.dest_root is None or self._dest_root_auto:
            self._apply_dest_root(source.parent, from_user=False)
        else:
            self._refresh_dest_folders()

    def _show_current(self) -> None:
        if not self.images:
            return

        path = self.images[self.index]
        total = len(self.images)

        self.filename_label.set_text(path.name)
        self.filename_label.set_tooltip_text(str(path))
        self.counter_label.set_text(f"{self.index + 1} of {total}")
        self.prev_button.set_sensitive(self.index > 0)
        self.next_button.set_sensitive(self.index < total - 1)
        self.skip_button.set_sensitive(total > 1)

        try:
            texture = Gdk.Texture.new_from_filename(str(path))
        except GLib.Error:
            self.picture.set_paintable(None)
            self.broken_name.set_text(path.name)
            self.image_stack.set_visible_child_name("broken")
        else:
            self.picture.set_paintable(texture)
            self.image_stack.set_visible_child_name("picture")

        self._schedule_suggestions()

    def _show_sorted(self) -> None:
        self._cancel_suggestions()
        self.picture.set_paintable(None)
        self.sidebar.set_visible(False)
        count = self.sorted_count
        word = "image" if count == 1 else "images"
        folder_name = self.folder.name if self.folder is not None else "this folder"
        self.empty_page.set_icon_name("object-select-symbolic")
        self.empty_page.set_title("All sorted!")
        self.empty_page.set_description(
            GLib.markup_escape_text(
                f"{count} {word} moved out of {folder_name}."
            )
        )
        self.stack.set_visible_child_name("empty")

    def _show_no_images_left(self) -> None:
        self._cancel_suggestions()
        self.picture.set_paintable(None)
        self.sidebar.set_visible(False)
        folder_name = self.folder.name if self.folder is not None else "this folder"
        self.empty_page.set_icon_name("user-trash-symbolic")
        self.empty_page.set_title("No images left")
        self.empty_page.set_description(
            GLib.markup_escape_text(
                f"There are no images left in {folder_name}."
            )
        )
        self.stack.set_visible_child_name("empty")

    # -- Destination folder ----------------------------------------------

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

    # -- Suggestions ------------------------------------------------------

    def _queue_suggestion_update(self, update: SuggestionUpdate) -> None:
        if self._closed:
            return
        GLib.idle_add(self._apply_suggestion_update, update)

    def _apply_suggestion_update(self, update: SuggestionUpdate) -> bool:
        if self._closed:
            return False
        previous = self._last_suggestion_update
        if (
            previous is not None
            and update.sequence
            and update.sequence <= previous.sequence
        ):
            # A worker that emitted earlier got queued on the main loop later.
            return False
        if (
            update.sequence
            and update.sequence <= self._suggestion_min_sequence
        ):
            # This update was already in the main loop when the panel was
            # reset for a new image/destination; it belongs to the old state.
            return False

        # Download/load progress is visible in the CLIP dialog even when no
        # source folder is open, so refresh it before the viewer-only checks.
        self._refresh_clip_dialog()

        if (
            not self.images
            or self.stack.get_visible_child_name() != "viewer"
        ):
            return False
        if update.query is not None and update.query != self.images[self.index]:
            return False

        # The controller caps snapshots, but keep the UI invariant local too:
        # only the first SUGGESTION_LIMIT rows are displayed or validated.
        matches = update.matches[:SUGGESTION_LIMIT]
        if not self._suggestion_matches_allowed(matches):
            # The destination folders changed while this scan was running.
            return False

        phase_changed = previous is None or previous.phase != update.phase
        self._last_suggestion_update = update
        self._render_suggestion_update(update, matches)
        if phase_changed:
            self._request_cache_stats()
        return False

    def _current_query_path(self) -> Path | None:
        """Resolve the image the suggestion panel is describing, if any."""

        images = getattr(self, "images", None)
        index = getattr(self, "index", 0)
        if not images or not isinstance(index, int):
            return None
        if not 0 <= index < len(images):
            return None
        try:
            return Path(images[index]).resolve()
        except (OSError, RuntimeError, TypeError, ValueError):
            return None

    def _suggestion_matches_allowed(
        self, matches: tuple[SuggestionMatch, ...]
    ) -> bool:
        """Reject folders this window must never suggest.

        A valid suggestion is one of the destination folders shown by this
        window, or a folder below one.  Both this method and the controller
        resolve those roots because the scanner resolves leaf folders: a
        destination child that is a symlink to another location therefore
        still matches its real target.  The destination root itself is never
        a candidate, even when a pathological self-referential child (for
        example ``dest/Self -> dest``) resolves to it.  Folders outside every
        destination (including other entries in the embedding cache) are
        rejected, and the source folder/tree, its ancestors, and the current
        query image are rejected too.  User folder exclusions reject their
        subtrees unless an inclusion override re-enables them.  The controller
        validates against the requested folders; this is the UI's own defence
        against a stale or crafted snapshot.
        """

        dest_root = getattr(self, "dest_root", None)
        if dest_root is None and matches:
            # Without a destination root there is no valid candidate.
            return False
        resolved_dest_root = (
            resolve_path(dest_root) if dest_root is not None else None
        )

        source = getattr(self, "folder", None)
        source = resolve_path(source) if source is not None else None
        query = self._current_query_path()
        excluded, included = self._clip_folder_filters()

        allowed_roots: list[Path] = []
        for destination in getattr(self, "_dest_folders", ()):
            try:
                # resolve_path() keeps the original entry when resolution
                # fails, so an unusable destination simply will not match any
                # resolved leaf.  Only a malformed entry (TypeError) escapes
                # that tolerance and is rejected here.
                allowed_roots.append(resolve_path(destination))
            except TypeError:
                return False

        for match in matches:
            folder = getattr(match, "folder", None)
            try:
                # Unlike resolve_path(), reject a match that cannot be
                # resolved: an unresolved path could bypass the checks below.
                folder = Path(folder).resolve()
            except (OSError, RuntimeError, TypeError, ValueError):
                return False
            # The destination root is never a suggestion, not even through a
            # self-referential symlinked child that also matches below.
            if resolved_dest_root is not None and folder == resolved_dest_root:
                return False
            if not any(
                is_within(folder, root) for root in allowed_roots
            ):
                return False
            # User exclusions apply unless an inclusion override re-enables
            # the folder (or one of its ancestors).
            if self._clip_folder_blocked(folder, excluded, included):
                return False
            # The query image itself is not a folder candidate.
            if query is not None and folder == query:
                return False
            if source is not None:
                # The source folder itself and everything below it.
                if is_within(folder, source):
                    return False
                # Every ancestor of the source folder.
                if folder in source.parents:
                    return False
        return True

    def _render_suggestion_update(
        self,
        update: SuggestionUpdate,
        matches: tuple[SuggestionMatch, ...],
    ) -> None:
        self.suggestion_spinner.stop()
        self.suggestion_spinner.set_visible(False)
        self.suggestion_progress.set_visible(False)
        self.suggestion_cancel_button.set_visible(False)
        self._set_suggestion_action(None, None)
        self.suggestion_status.set_tooltip_text(None)

        phase = update.phase

        if phase == PHASE_RUNTIME_MISSING:
            self._render_suggestion_rows(())
            self.suggestion_status.set_text(
                update.message
                or "CLIP suggestions need the optional ML runtime."
            )
            return

        if phase == PHASE_MODEL_MISSING:
            self._render_suggestion_rows(())
            self.suggestion_status.set_text(
                update.message
                or "Install the CLIP model to get folder suggestions."
            )
            self._set_suggestion_action(
                "Download CLIP model (about 89 MB)", "download"
            )
            return

        if phase == PHASE_LOADING_MODEL:
            self._render_suggestion_rows(())
            self.suggestion_spinner.set_visible(True)
            self.suggestion_spinner.start()
            if update.download_total > 0:
                percent = update.download_percent
                text = "Downloading CLIP model…"
                if percent is not None:
                    text += f" {percent:.0f}%"
                if update.download_speed is not None:
                    text += f" · {human_size(update.download_speed)}/s"
                self.suggestion_status.set_text(text)
                self.suggestion_status.set_tooltip_text(
                    f"{human_size(update.downloaded)} of "
                    f"{human_size(update.download_total)}"
                )
                fraction = update.download_fraction
                if fraction is not None:
                    self.suggestion_progress.set_visible(True)
                    self.suggestion_progress.set_fraction(fraction)
                self.suggestion_cancel_button.set_visible(True)
            else:
                self.suggestion_status.set_text(
                    update.message or "Preparing CLIP suggestions…"
                )
            return

        if phase == PHASE_SCANNING:
            self._render_suggestion_rows(matches)
            self.suggestion_status.set_text(
                update.message or "Scanning images…"
            )
            self.suggestion_spinner.set_visible(True)
            self.suggestion_spinner.start()
            fraction = update.scan_fraction
            if fraction is not None:
                self.suggestion_progress.set_visible(True)
                self.suggestion_progress.set_fraction(fraction)
            return

        if phase == PHASE_READY:
            self._render_suggestion_rows(matches)
            if update.query is None and update.message:
                self.suggestion_status.set_text(update.message)
                return
            if update.errors:
                errors = (
                    f" {len(update.errors)} file"
                    + ("" if len(update.errors) == 1 else "s")
                    + " could not be read."
                )
                self.suggestion_status.set_tooltip_text(
                    "\n".join(update.errors)
                )
            else:
                errors = ""
            if matches:
                word = "image" if update.total == 1 else "images"
                self.suggestion_status.set_text(
                    f"Scanned {update.total} {word}.{errors}"
                )
            else:
                word = "image" if update.total == 1 else "images"
                self.suggestion_status.set_text(
                    f"Scanned {update.total} {word}; no similar folders "
                    f"found.{errors}"
                )
            return

        if phase == PHASE_QUERY_ERROR:
            self._render_suggestion_rows(())
            self.suggestion_status.set_text(
                "Couldn't analyze this image. Manual sorting still works."
            )
            if update.query_error:
                self.suggestion_status.set_tooltip_text(update.query_error)
            return

        if phase == PHASE_ERROR:
            self._render_suggestion_rows(())
            self.suggestion_status.set_text(
                update.message or "CLIP suggestions hit an error."
            )
            if update.errors:
                self.suggestion_status.set_tooltip_text(
                    "\n".join(update.errors)
                )
            self._set_suggestion_action("Retry", "retry")
            return

        # Unknown phase: keep the panel usable and show the message.
        self._render_suggestion_rows(matches)
        self.suggestion_status.set_text(update.message or "")

    def _render_suggestion_rows(
        self, matches: tuple[SuggestionMatch, ...]
    ) -> None:
        matches = matches[:SUGGESTION_LIMIT]
        child = self.suggestion_box.get_first_child()
        while child is not None:
            next_child = child.get_next_sibling()
            self.suggestion_box.remove(child)
            child = next_child

        self._suggestion_folders = [match.folder for match in matches]
        for position, match in enumerate(matches, start=1):
            self.suggestion_box.append(
                self._make_suggestion_button(position, match)
            )
        self.suggestion_box.set_visible(bool(matches))

    def _suggestion_parent_label(self, folder: Path) -> str | None:
        """Return the dim subtitle for a nested folder row.

        Folders directly inside the destination root get no subtitle.  Nested
        ones show their path relative to the root (for example ``gachiakuta``
        for ``dest/gachiakuta/Tamsy``).  A destination child that is a symlink
        to another location is resolved by the scanner, so its leaves are not
        below ``dest_root`` after resolution; those are relabelled with the
        child's display name plus the path below its target (for example
        ``Link/Series``).  A genuinely foreign folder should not reach this
        point, but falls back to the full parent path so stale data still
        renders without raising.
        """

        try:
            folder = Path(folder)
            parent = folder.parent
        except (TypeError, ValueError):
            # Malformed data from a stale/broken snapshot: no subtitle beats
            # raising on the GTK thread.
            return None
        dest_root = getattr(self, "dest_root", None)
        if dest_root is not None:
            resolved_parent: Path | None = None
            try:
                resolved_parent = resolve_path(parent)
                relative = resolved_parent.relative_to(
                    resolve_path(dest_root)
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                pass
            else:
                if relative == Path("."):
                    return None
                return str(relative)

            # The parent is outside the destination root, but it may sit
            # below a destination child that links elsewhere.  Use the
            # child's display name so the subtitle stays meaningful instead
            # of showing the link target's absolute path.
            if resolved_parent is not None:
                for child in getattr(self, "_dest_folders", ()):
                    try:
                        child = Path(child)
                    except (TypeError, ValueError):
                        continue
                    try:
                        relative = resolved_parent.relative_to(
                            resolve_path(child)
                        )
                    except (OSError, RuntimeError, TypeError, ValueError):
                        continue
                    if relative == Path("."):
                        return child.name
                    return f"{child.name}/{relative}"
        return str(parent)

    def _make_suggestion_button(
        self, position: int, match: SuggestionMatch
    ) -> Gtk.Button:
        button = Gtk.Button()
        button.add_css_class("flat")
        button.add_css_class("dest-button")
        button.add_css_class("suggestion-button")
        button.set_halign(Gtk.Align.FILL)
        button.set_hexpand(True)

        tooltip_lines = [str(match.folder)]
        if match.best_image is not None:
            tooltip_lines.append(f"Best match: {match.best_image}")
            tooltip_lines.append(
                f"Best score: {match.best_score:.3f}"
            )
        else:
            tooltip_lines.append("Best match: not available")
        tooltip_lines.append(
            f"{match.image_count} matching image"
            + ("" if match.image_count == 1 else "s")
            + " scanned"
        )
        button.set_tooltip_text("\n".join(tooltip_lines))

        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)

        rank = Gtk.Label(label=f"{position}.", xalign=0.0)
        rank.add_css_class("suggestion-rank")
        row.append(rank)

        name = Gtk.Label(label=match.folder.name, xalign=0.0)
        name.set_hexpand(True)
        name.set_ellipsize(Pango.EllipsizeMode.END)

        parent_text = self._suggestion_parent_label(match.folder)
        if parent_text is None:
            row.append(name)
        else:
            text_box = Gtk.Box(
                orientation=Gtk.Orientation.VERTICAL, spacing=0
            )
            text_box.set_hexpand(True)
            text_box.append(name)

            parent = Gtk.Label(label=parent_text, xalign=0.0)
            parent.add_css_class("suggestion-parent")
            parent.set_ellipsize(Pango.EllipsizeMode.END)
            text_box.append(parent)
            row.append(text_box)

        score = Gtk.Label(label=f"{match.score:.3f}", xalign=1.0)
        score.add_css_class("suggestion-score")
        row.append(score)

        button.set_child(row)
        self._wire_folder_row(button, match.folder)
        return button

    def _set_suggestion_action(
        self, label: str | None, mode: str | None
    ) -> None:
        if label is None:
            self.suggestion_action_button.set_visible(False)
            self._suggestion_action_mode = None
            return
        self.suggestion_action_button.set_label(label)
        self.suggestion_action_button.set_visible(True)
        self._suggestion_action_mode = mode

    def _on_suggestion_action_clicked(self, _button: Gtk.Button) -> None:
        mode = self._suggestion_action_mode
        if self._suggestions is None:
            return
        if mode == "download":
            self._suggestions.download_model()
        elif mode == "retry":
            self._suggestions.retry()

    def _cancel_suggestion_download(self) -> None:
        if self._suggestions is not None:
            self._suggestions.cancel_download()

    def _cancel_suggestion_timer(self) -> None:
        if self._suggestion_timer_id is not None:
            GLib.source_remove(self._suggestion_timer_id)
            self._suggestion_timer_id = None

    def _cancel_suggestions(self) -> None:
        self._cancel_suggestion_timer()
        if self._suggestions is not None:
            self._suggestions.clear_request()

    def _clip_destructive_active(self) -> bool:
        if getattr(self, "_clip_destructive_running", False):
            return True
        suggestions = getattr(self, "_suggestions", None)
        return bool(
            suggestions is not None
            and getattr(suggestions, "is_maintaining", False)
        )

    def _show_suggestion_notice(self, message: str) -> None:
        suggestions = getattr(self, "_suggestions", None)
        if suggestions is not None:
            last = suggestions.last_update
            if last is not None and last.sequence:
                self._suggestion_min_sequence = max(
                    getattr(self, "_suggestion_min_sequence", 0),
                    last.sequence,
                )
        self._render_suggestion_rows(())
        self._set_suggestion_action(None, None)
        self.suggestion_cancel_button.set_visible(False)
        self.suggestion_status.set_tooltip_text(None)
        self._set_suggestion_message(message)

    def _schedule_suggestions(self) -> None:
        self._cancel_suggestions()
        if self._clip_destructive_active():
            self._show_suggestion_notice("CLIP maintenance is running…")
            return
        self._reset_suggestion_panel()

        if self._closed or not self.images:
            return
        if self.stack.get_visible_child_name() != "viewer":
            return
        if self.dest_root is None:
            self._set_suggestion_message(
                "Choose a destination folder to get suggestions."
            )
            return
        if not self._dest_folders:
            self._set_suggestion_message(
                "No destination folders to scan."
            )
            return
        folders, _excluded, _included = self._clip_scan_destinations()
        if not folders:
            self._set_suggestion_message(
                "All destination folders are excluded from CLIP."
            )
            return
        self._suggestion_timer_id = GLib.timeout_add(
            150, self._start_suggestion_scan
        )

    def _start_suggestion_scan(self) -> bool:
        self._suggestion_timer_id = None
        if (
            self._closed
            or self._suggestions is None
            or not self.images
            or self.stack.get_visible_child_name() != "viewer"
        ):
            return False
        if self._clip_destructive_active():
            self._show_suggestion_notice("CLIP maintenance is running…")
            return False

        if self.dest_root is None:
            self._set_suggestion_message(
                "Choose a destination folder to get suggestions."
            )
            return False

        folders, excluded, included = self._clip_scan_destinations()
        if not folders:
            if not getattr(self, "_dest_folders", ()):
                message = "No destination folders to scan."
            else:
                message = "All destination folders are excluded from CLIP."
            self._set_suggestion_message(message)
            return False

        query = self.images[self.index]
        upcoming = tuple(self.images[self.index + 1 : self.index + 3])
        accepted = self._suggestions.request_scan(
            query,
            upcoming=upcoming,
            folders=folders,
            recursive=True,
            blocked_folders=excluded,
            included_folders=included,
        )
        if accepted is False:
            self._show_suggestion_notice("CLIP maintenance is running…")
        return False

    def _reset_suggestion_panel(self) -> None:
        if self._suggestions is not None:
            last = self._suggestions.last_update
            if last is not None and last.sequence:
                # Drop updates that were already queued for the previous
                # image/destination but have not reached the main loop yet.
                self._suggestion_min_sequence = max(
                    self._suggestion_min_sequence, last.sequence
                )
        self._render_suggestion_rows(())
        self.suggestion_status.set_text("Checking CLIP suggestions…")
        self.suggestion_status.set_tooltip_text(None)
        self.suggestion_spinner.set_visible(True)
        self.suggestion_spinner.start()
        self.suggestion_progress.set_visible(False)
        self.suggestion_cancel_button.set_visible(False)
        self._set_suggestion_action(None, None)

    def _set_suggestion_message(self, message: str) -> None:
        self.suggestion_spinner.stop()
        self.suggestion_spinner.set_visible(False)
        self.suggestion_progress.set_visible(False)
        self.suggestion_status.set_text(message)

    def _restart_suggestions_if_viewing(self) -> None:
        if (
            not self._closed
            and self.images
            and self.stack.get_visible_child_name() == "viewer"
        ):
            self._schedule_suggestions()

    def _move_to_suggestion(self, index: int) -> bool:
        if index >= len(self._suggestion_folders):
            return False
        self._move_to(self._suggestion_folders[index])
        return True

    def _relocate_cached_image(
        self, source: Path, destination: Path
    ) -> None:
        """Best-effort move of one CLIP cache entry after the file moved."""

        suggestions = getattr(self, "_suggestions", None)
        if suggestions is None:
            return
        relocate = getattr(suggestions, "relocate_cached_image", None)
        if not callable(relocate):
            return
        try:
            relocate(source, destination)
        except Exception as exc:  # noqa: BLE001 - never block a move
            ml_env.log(f"cannot relocate cached image: {exc}")

    def _on_close_request(self, _window: Adw.ApplicationWindow) -> bool:
        self._closed = True
        self._cancel_suggestion_timer()
        if self._suggestions is not None:
            self._suggestions.close()
        return False

    def _on_destroy(self, _window: Adw.ApplicationWindow) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel_suggestion_timer()
        if self._suggestions is not None:
            self._suggestions.close()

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

    # -- Sorting ----------------------------------------------------------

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

    # -- Actions ----------------------------------------------------------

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

    def show_message(self, message: str) -> None:
        """Show a short message in the main window's toast overlay."""

        self._toast(message, timeout=4)

    def _clip_dialog_open(self) -> bool:
        dialog = getattr(self, "_clip_dialog", None)
        if dialog is None:
            return False
        try:
            return bool(dialog.get_visible() and dialog.get_mapped())
        except AttributeError:
            return False

    def _toast(self, message: str, timeout: int = 2) -> None:
        overlay = self.toast_overlay
        if self._clip_dialog_open():
            overlay = getattr(self, "_clip_toast_overlay", overlay)
        overlay.dismiss_all()
        toast = Adw.Toast(title=message)
        toast.set_timeout(timeout)
        overlay.add_toast(toast)

    def _alert_parent(self):
        return self._clip_dialog if self._clip_dialog_open() else self

    def _show_error(self, heading: str, body: str) -> None:
        dialog = Adw.AlertDialog(heading=heading, body=body)
        dialog.set_property("body-use-markup", False)
        dialog.set_property("heading-use-markup", False)
        dialog.add_response("ok", "OK")
        dialog.set_default_response("ok")
        dialog.set_close_response("ok")
        dialog.present(self._alert_parent())

    # -- CLIP maintenance -------------------------------------------------

    def _confirm_clip_action(
        self,
        heading: str,
        body: str,
        confirm_label: str,
        on_confirm,
    ) -> None:
        dialog = Adw.AlertDialog(heading=heading, body=body)
        dialog.set_property("body-use-markup", False)
        dialog.set_property("heading-use-markup", False)
        dialog.add_response("cancel", "Cancel")
        dialog.add_response("confirm", confirm_label)
        dialog.set_response_appearance(
            "confirm", Adw.ResponseAppearance.DESTRUCTIVE
        )
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")

        def on_response(_dialog, response: str) -> None:
            if response == "confirm" and not self._closed:
                on_confirm()

        dialog.connect("response", on_response)
        dialog.present(self._alert_parent())

    def _start_clip_maintenance(
        self,
        heading: str,
        work,
        done,
        *,
        destructive: bool = False,
        on_error=None,
    ) -> None:
        if self._clip_maintenance_running:
            return
        self._clip_maintenance_running = True
        self._clip_destructive_running = destructive
        self._invalidate_cache_stats()
        self._refresh_clip_dialog()

        def runner() -> None:
            result = None
            try:
                result = work()
            except Exception as exc:  # noqa: BLE001 - shown in a dialog
                error = str(exc)
            else:
                error = None
            GLib.idle_add(
                self._finish_clip_maintenance,
                heading,
                result,
                error,
                done,
                on_error,
            )

        threading.Thread(
            target=runner,
            name="fanart-sort-clip-maintenance",
            daemon=True,
        ).start()

    def _finish_clip_maintenance(
        self, heading: str, result, error: str | None, done, on_error=None
    ) -> bool:
        self._clip_maintenance_running = False
        self._clip_destructive_running = False
        self._invalidate_cache_stats()
        if self._closed:
            return False
        if error is not None:
            self._show_error(heading, error)
            if on_error is not None:
                try:
                    on_error(error)
                except Exception as exc:  # noqa: BLE001 - keep the UI alive
                    ml_env.log(f"maintenance error callback failed: {exc}")
        else:
            try:
                done(result)
            except Exception as exc:  # noqa: BLE001 - keep the UI alive
                self._show_error(heading, str(exc))
        self._refresh_clip_dialog()
        self._request_cache_stats()
        return False

    @staticmethod
    def _clip_cache_delete_body(stats) -> str:
        entries = int(getattr(stats, "entries", 0) or 0)
        size = int(getattr(stats, "bytes", 0) or 0)
        if stats is not None and entries > 0:
            return (
                f"Delete {entries:,} cached embedding"
                + ("" if entries == 1 else "s")
                + f" ({human_size(size)})?"
            )
        if stats is not None and size > 0:
            return f"Delete the cached embedding files ({human_size(size)})?"
        return (
            "Delete the embedding cache? The next scan will rebuild the "
            "embeddings it needs."
        )

    def _on_clear_cache_clicked(self) -> None:
        suggestions = self._suggestions
        if suggestions is None:
            return
        # Never walk the cache directory on the GTK thread.  Use the last
        # asynchronously collected snapshot; when it is not available yet,
        # fall back to a generic confirmation.
        stats = getattr(self, "_cache_stats", None)
        entries = int(getattr(stats, "entries", 0) or 0)
        size = int(getattr(stats, "bytes", 0) or 0)
        if stats is not None and entries <= 0 and size <= 0:
            self._toast("The embedding cache is already empty.")
            return

        self._confirm_clip_action(
            "Delete embedding cache?",
            self._clip_cache_delete_body(stats),
            "Delete",
            lambda: self._clear_cache_confirmed(suggestions),
        )

    def _on_delete_cache_and_rescan_clicked(self) -> None:
        suggestions = self._suggestions
        if suggestions is None:
            return
        stats = getattr(self, "_cache_stats", None)
        entries = int(getattr(stats, "entries", 0) or 0)
        size = int(getattr(stats, "bytes", 0) or 0)
        if stats is not None and entries <= 0 and size <= 0:
            self._toast("The embedding cache is already empty. Rescanning…")
            self.refresh_files()
            return

        self._confirm_clip_action(
            "Delete embedding cache and rescan?",
            self._clip_cache_delete_body(stats),
            "Delete and rescan",
            lambda: self._delete_cache_and_rescan_confirmed(suggestions),
        )

    def _clear_cache_confirmed(self, suggestions: SuggestionController) -> None:
        # Stop the window's pending timer as well as the controller's scan;
        # clear_cache() waits for the worker before deleting anything.
        self._cancel_suggestions()
        self._show_suggestion_notice("Deleting the embedding cache…")

        def done(_result) -> None:
            self._show_suggestion_notice(
                "Embedding cache deleted. Use Rescan files to rebuild "
                "suggestions."
            )
            self._toast(
                "Embedding cache deleted. Use Rescan files to rebuild "
                "suggestions.",
                timeout=4,
            )

        self._start_clip_maintenance(
            "Couldn't delete the embedding cache",
            suggestions.clear_cache,
            done,
            destructive=True,
        )

    def _delete_cache_and_rescan_confirmed(
        self, suggestions: SuggestionController
    ) -> None:
        self._cancel_suggestions()
        self._show_suggestion_notice("Deleting the embedding cache…")

        def done(_result) -> None:
            # _finish_clip_maintenance() has already cleared the maintenance
            # flags, so refresh_files() is allowed to scan again.
            self._toast("Embedding cache deleted. Rescanning files…", timeout=3)
            self.refresh_files()

        self._start_clip_maintenance(
            "Couldn't delete the embedding cache",
            suggestions.clear_cache,
            done,
            destructive=True,
        )

    def _on_prune_cache_clicked(self) -> None:
        suggestions = self._suggestions
        if suggestions is None:
            return

        def done(removed) -> None:
            removed = int(removed or 0)
            if removed:
                word = "entry" if removed == 1 else "entries"
                self._toast(
                    f"Pruned {removed:,} stale cache {word}.",
                    timeout=3,
                )
            else:
                self._toast("No stale cache entries to prune.")

        self._start_clip_maintenance(
            "Couldn't prune the embedding cache",
            suggestions.prune_cache,
            done,
        )

    def _on_open_cache_folder_clicked(self) -> None:
        if self._suggestions is None:
            return
        try:
            root = self._suggestions.cache_root
        except Exception as exc:  # noqa: BLE001 - defensive
            self._show_error("Couldn't find the cache folder", str(exc))
            return
        self._open_clip_folder(root, "embedding cache")

    def _on_open_model_folder_clicked(self) -> None:
        if self._suggestions is None:
            return
        try:
            root = self._suggestions.model_root
        except Exception as exc:  # noqa: BLE001 - defensive
            self._show_error("Couldn't find the model folder", str(exc))
            return
        self._open_clip_folder(root, "CLIP model")

    def _open_clip_folder(self, path: Path, label: str) -> None:
        path = Path(path)
        if not path.is_dir():
            self._toast(f"The {label} folder doesn't exist yet.")
            return
        uri = Gio.File.new_for_path(str(path)).get_uri()
        try:
            opened = Gio.AppInfo.launch_default_for_uri(uri, None)
        except GLib.Error as exc:
            self._show_error(f"Couldn't open the {label} folder", str(exc))
            return
        if not opened:
            self._toast(f"Couldn't open the {label} folder.")

    def _on_download_model_clicked(self) -> None:
        suggestions = self._suggestions
        if suggestions is None:
            return
        if suggestions.model_busy:
            self._toast("The CLIP model is already being prepared.")
            return
        if not suggestions.download_model():
            self._toast("A CLIP model download is already running.")
        self._refresh_clip_dialog()

    def _on_remove_model_clicked(self) -> None:
        suggestions = self._suggestions
        if suggestions is None:
            return
        if not suggestions.model_installed:
            self._toast("The CLIP model is not installed.")
            return
        if suggestions.model_busy:
            self._toast("Wait for the CLIP model to finish first.")
            return

        size_label = suggestions.model_size_label
        body = (
            f"Delete the {size_label} CLIP model? Suggestions stop working "
            "until you download it again."
        )

        def confirmed() -> None:
            def done(result) -> None:
                if result == REMOVE_MODEL_REMOVED:
                    self._toast("CLIP model removed.")
                elif result == REMOVE_MODEL_BUSY:
                    self._toast("Wait for the CLIP model to finish first.")
                else:
                    self._toast("The CLIP model was already removed.")

            self._start_clip_maintenance(
                "Couldn't remove the CLIP model",
                suggestions.remove_model,
                done,
                destructive=True,
            )

        self._confirm_clip_action(
            "Remove CLIP model?", body, "Remove", confirmed
        )

    def _on_verify_model_clicked(self) -> None:
        suggestions = self._suggestions
        if suggestions is None:
            return
        if not suggestions.model_installed:
            self._toast("The CLIP model is not installed.")
            return
        if suggestions.model_busy:
            self._toast("Wait for the CLIP model to finish first.")
            return

        def done(problems) -> None:
            problems = list(problems or ())
            if problems:
                self._show_error(
                    "CLIP model verification failed",
                    "\n".join(problems),
                )
            else:
                self._toast("CLIP model verified.", timeout=4)

        self._start_clip_maintenance(
            "Couldn't verify the CLIP model",
            suggestions.verify_model,
            done,
        )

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
