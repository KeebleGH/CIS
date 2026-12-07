"""Application entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gio, GLib, Gtk

from . import ml_env
from .bootstrap_window import BootstrapWindow
from .core import APP_DISPLAY_NAME, APP_ID, APP_NAME
from .window import MainWindow


class FanartSortApplication(Adw.Application):
    """Single-window GTK application."""

    def __init__(
        self,
        initial_folder: Path | None = None,
        argv: list[str] | None = None,
        startup_error: str | None = None,
    ) -> None:
        super().__init__(
            application_id=APP_ID,
            flags=Gio.ApplicationFlags.FLAGS_NONE,
        )
        self.initial_folder = initial_folder
        self.argv = list(argv or [])
        self.startup_error = startup_error
        self.window: MainWindow | None = None
        self.bootstrap_window: BootstrapWindow | None = None
        self.restart_pending = False

    def do_startup(self) -> None:
        Adw.Application.do_startup(self)
        GLib.set_prgname(APP_NAME)
        GLib.set_application_name(APP_DISPLAY_NAME)
        Gtk.Window.set_default_icon_name(APP_ID)

    def do_activate(self) -> None:
        if self.window is not None:
            self.window.present()
            return
        if self.bootstrap_window is not None:
            self.bootstrap_window.present()
            return

        if ml_env.current_ready():
            self._open_main_window()
            return

        if ml_env.reexec_attempted():
            self._open_main_window(
                "CLIP suggestions are still unavailable after setup. "
                "Run `python3 -m fanartsort.model_cli setup` to retry. "
                "Manual sorting still works."
            )
            return

        if self.startup_error is not None:
            self._open_main_window(self.startup_error)
            return

        if ml_env.auto_install_enabled() and not ml_env.env_usable_for_host():
            self.bootstrap_window = BootstrapWindow(
                application=self,
                on_ready=self._on_bootstrap_ready,
                on_skip=self._on_bootstrap_skip,
            )
            self.bootstrap_window.present()
            return

        self._open_main_window(
            "CLIP suggestions are not installed. Run "
            "`python3 -m fanartsort.model_cli setup` to enable them. "
            "Manual sorting still works."
        )

    def _open_main_window(self, message: str | None = None) -> None:
        if self.window is None:
            self.window = MainWindow(
                application=self, initial_folder=self.initial_folder
            )
        self.window.present()
        if message:
            self.window.show_message(message)

    def _on_bootstrap_ready(self) -> None:
        window = self.bootstrap_window
        self.bootstrap_window = None
        if window is not None:
            window.destroy()
        try:
            supported = ml_env.app_restart_supported()
        except Exception:
            supported = False
        if not supported:
            self._open_main_window(
                "CLIP suggestion dependencies are installed, but the private "
                "environment cannot open GTK. Run the app with the system "
                "Python to use it. Manual sorting still works."
            )
            return
        self.restart_pending = True
        self.quit()

    def _on_bootstrap_skip(self, message: str | None) -> None:
        self.bootstrap_window = None
        self._open_main_window(message)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    folder: Path | None = None
    if args and not args[0].startswith("-"):
        folder = Path(args[0]).expanduser()

    startup_error: str | None = None
    try:
        if ml_env.reexec_if_ready("fanartsort", args):
            return 0
    except ml_env.MlEnvError as exc:
        startup_error = str(exc)
        ml_env.log(f"startup restart failed: {exc}")

    app = FanartSortApplication(folder, args, startup_error=startup_error)
    code = app.run([sys.argv[0]])
    if app.restart_pending:
        try:
            ml_env.reexec("fanartsort", args)
        except ml_env.MlEnvError as exc:
            ml_env.log(f"app restart failed: {exc}")
            print(f"fanart-sort: {exc}", file=sys.stderr)
            return 1
    return code
