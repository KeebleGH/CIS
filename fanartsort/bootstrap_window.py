"""Startup window shown while the private ML environment is prepared."""

from __future__ import annotations

import threading
from typing import Any, Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, GLib, Gtk

from . import ml_env
from .core import APP_DISPLAY_NAME


class BootstrapWindow(Adw.ApplicationWindow):
    """Progress window for the one-time ML dependency installation.

    The actual work happens on a worker thread; GTK is only touched through
    ``GLib.idle_add`` callbacks.  ``installer`` is injectable for tests.
    """

    def __init__(
        self,
        *,
        application: Adw.Application,
        on_ready: Callable[[], None],
        on_skip: Callable[[str | None], None],
        installer: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(
            application=application,
            title=APP_DISPLAY_NAME,
            default_width=520,
            default_height=330,
            resizable=False,
        )
        self.set_modal(True)
        self._on_ready = on_ready
        self._on_skip = on_skip
        self._installer = installer or ml_env.install
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._pulse_id: int | None = None
        self._alive = True

        self._build_ui()
        self.connect("close-request", self._on_close_request)
        self._start_install()

    # -- UI ---------------------------------------------------------------

    def _build_ui(self) -> None:
        toolbar = Adw.ToolbarView()
        header = Adw.HeaderBar()
        header.set_title_widget(
            Adw.WindowTitle(title="Preparing CLIP suggestions")
        )
        toolbar.add_top_bar(header)

        box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=18,
            margin_top=28,
            margin_bottom=28,
            margin_start=32,
            margin_end=32,
        )

        self.spinner = Gtk.Spinner()
        self.spinner.set_size_request(38, 38)
        self.spinner.set_halign(Gtk.Align.CENTER)
        box.append(self.spinner)

        heading = Gtk.Label(
            label="One-time setup",
            wrap=True,
            justify=Gtk.Justification.CENTER,
        )
        heading.add_css_class("title-2")
        box.append(heading)

        self.status_label = Gtk.Label(
            label="Checking CLIP suggestion dependencies…",
            wrap=True,
            justify=Gtk.Justification.CENTER,
            xalign=0.5,
        )
        self.status_label.add_css_class("dim-label")
        box.append(self.status_label)

        self.detail_label = Gtk.Label(
            label=(
                "numpy, Pillow and onnxruntime will be installed into a "
                "private folder. No system pip and no root access are needed. "
                "The CLIP model weights download separately in the app, and "
                "manual sorting works without them."
            ),
            wrap=True,
            justify=Gtk.Justification.CENTER,
            xalign=0.5,
        )
        self.detail_label.add_css_class("caption")
        self.detail_label.add_css_class("dim-label")
        box.append(self.detail_label)

        self.progress = Gtk.ProgressBar()
        self.progress.set_pulse_step(0.08)
        box.append(self.progress)

        self.skip_button = Gtk.Button(label="Skip for now")
        self.skip_button.add_css_class("flat")
        self.skip_button.set_halign(Gtk.Align.CENTER)
        self.skip_button.connect("clicked", lambda _button: self._skip())
        box.append(self.skip_button)

        toolbar.set_content(box)
        self.set_content(toolbar)

    # -- Installer thread -------------------------------------------------

    def _start_install(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._alive = True
        self._cancel = threading.Event()
        self.status_label.set_text("Checking CLIP suggestion dependencies…")
        self.detail_label.set_text(
            "numpy, Pillow and onnxruntime will be installed into a private "
            "folder. No system pip and no root access are needed. The CLIP "
            "model weights download separately in the app, and manual sorting "
            "works without them."
        )
        self.spinner.start()
        self.skip_button.set_sensitive(True)
        self._start_pulse()
        self._thread = threading.Thread(
            target=self._worker, name="fanart-sort-ml-setup", daemon=True
        )
        self._thread.start()

    def _worker(self) -> None:
        try:
            self._installer(
                progress=self._progress_from_thread,
                cancel=self._cancel,
            )
        except ml_env.InstallCancelled:
            GLib.idle_add(self._finish_cancelled)
        except Exception as exc:  # noqa: BLE001 - shown in the dialog
            ml_env.log(f"bootstrap failed: {exc}")
            GLib.idle_add(self._finish_error, exc)
        else:
            GLib.idle_add(self._finish_ready)

    def _progress_from_thread(self, stage: ml_env.InstallStage) -> None:
        GLib.idle_add(self._apply_stage, stage)

    def _apply_stage(self, stage: ml_env.InstallStage) -> bool:
        if not self._alive:
            return False
        message = stage.message or stage.stage
        if len(message) > 160:
            message = message[:157] + "…"
        self.status_label.set_text(message)
        if stage.fraction is not None:
            self.progress.set_fraction(
                max(0.0, min(1.0, float(stage.fraction)))
            )
        else:
            self.progress.pulse()
        return False

    def _start_pulse(self) -> None:
        self._stop_pulse()
        self._pulse_id = GLib.timeout_add(120, self._pulse)

    def _stop_pulse(self) -> None:
        if self._pulse_id is not None:
            GLib.source_remove(self._pulse_id)
            self._pulse_id = None

    def _pulse(self) -> bool:
        if not self._alive:
            self._pulse_id = None
            return False
        self.progress.pulse()
        return True

    # -- Completion -------------------------------------------------------

    def _finish_ready(self) -> bool:
        if not self._alive:
            return False
        self._alive = False
        self._stop_pulse()
        self.spinner.stop()
        self.progress.set_fraction(1.0)
        self.status_label.set_text("Ready. Restarting…")
        self.skip_button.set_sensitive(False)
        self._on_ready()
        return False

    def _finish_cancelled(self) -> bool:
        if not self._alive:
            return False
        self._skip("CLIP suggestion setup was skipped.")
        return False

    def _finish_error(self, exc: Exception) -> bool:
        if not self._alive:
            return False
        self._stop_pulse()
        self.spinner.stop()
        self.status_label.set_text("Setup failed")
        self.detail_label.set_text(
            "The app can still sort images manually, but CLIP suggestions "
            "will be unavailable until setup succeeds. The CLIP model "
            "weights are a separate download in the app."
        )

        detail = str(exc)
        if len(detail) > 1200:
            detail = detail[:1197] + "…"
        dialog = Adw.AlertDialog(
            heading="Couldn't prepare CLIP suggestions",
            body=(
                f"{detail}\n\n"
                f"{ml_env.install_hint()}\n\n"
                f"Details are in {ml_env.log_path()}"
            ),
        )
        dialog.set_property("body-use-markup", False)
        dialog.set_property("heading-use-markup", False)
        dialog.add_response("skip", "Continue without CLIP suggestions")
        dialog.add_response("retry", "Retry")
        dialog.set_response_appearance(
            "retry", Adw.ResponseAppearance.SUGGESTED
        )
        dialog.set_default_response("retry")
        dialog.set_close_response("skip")
        dialog.connect("response", self._on_error_response)
        dialog.present(self)
        return False

    def _on_error_response(
        self, _dialog: Adw.AlertDialog, response: str
    ) -> None:
        if response == "retry":
            self._start_install()
        else:
            self._skip(
                "CLIP suggestions are unavailable; run "
                "`python3 -m fanartsort.model_cli setup` later. "
                "Manual sorting still works."
            )

    def _skip(self, message: str | None = None) -> None:
        if not self._alive:
            return
        self._alive = False
        self._cancel.set()
        self._stop_pulse()
        self.spinner.stop()
        self.destroy()
        self._on_skip(message)

    def _on_close_request(self, _window: Adw.ApplicationWindow) -> bool:
        if not self._alive:
            return False
        self._alive = False
        self._cancel.set()
        self._stop_pulse()
        self.spinner.stop()
        self.status_label.set_text("Cancelling…")
        self.detail_label.set_text("Waiting for the installer to stop.")
        self.skip_button.set_sensitive(False)
        if self._thread is None or not self._thread.is_alive():
            return False
        # Keep the window alive until the worker notices the cancel and the
        # pip child has been terminated, then let the application quit.
        GLib.timeout_add(100, self._wait_for_worker_then_close)
        return True

    def _wait_for_worker_then_close(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        self.destroy()
        return False
