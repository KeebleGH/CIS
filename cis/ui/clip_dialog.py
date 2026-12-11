"""CLIP settings dialog: model, cache and download controls."""

from __future__ import annotations

import threading

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, GLib, Gtk

from ..model_catalog import human_size
from ..suggestions import PHASE_LOADING_MODEL

_CLIP_DIALOG_WIDTH = 560


class _ClipDialogMixin:
    """CLIP settings dialog: model, cache and download controls.

    The dialog is assembled and refreshed by this mixin; MainWindow
    supplies the state and the surrounding window.
    """

    @staticmethod
    def _require_clip_dialog_support() -> None:
        if getattr(Adw, "Dialog", None) is None:
            raise RuntimeError(
                "The CLIP dialog requires libadwaita 1.5 or newer. "
                "Please upgrade libadwaita to use this version of CIS."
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
            name="cis-cache-stats",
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

    def _clip_dialog_open(self) -> bool:
        dialog = getattr(self, "_clip_dialog", None)
        if dialog is None:
            return False
        try:
            return bool(dialog.get_visible() and dialog.get_mapped())
        except AttributeError:
            return False
