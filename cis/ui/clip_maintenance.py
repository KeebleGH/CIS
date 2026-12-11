"""CLIP cache and model maintenance actions."""

from __future__ import annotations

import threading
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gio, GLib

from .. import ml_env
from ..model_catalog import human_size
from ..suggestions import (
    REMOVE_MODEL_BUSY,
    REMOVE_MODEL_REMOVED,
    SuggestionController,
)

class _ClipMaintenanceMixin:
    """CLIP cache and model maintenance actions.

    Destructive actions are confirmed and run on a worker while the
    window stays responsive.
    """

    def _clip_destructive_active(self) -> bool:
        if getattr(self, "_clip_destructive_running", False):
            return True
        suggestions = getattr(self, "_suggestions", None)
        return bool(
            suggestions is not None
            and getattr(suggestions, "is_maintaining", False)
        )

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
            name="cis-clip-maintenance",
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
