"""Re-exec into the private environment and orchestrate installation."""

from __future__ import annotations

import importlib
import os
import sys
import threading
from pathlib import Path
from typing import NoReturn, Sequence

install_module = importlib.import_module(".install", __package__)
from . import status
from .paths import (
    REEXEC_VAR,
    default_env_dir,
    env_python,
    log,
)
from .status import (
    InstallError,
    MissingMlDependency,
    MlEnvError,
    ProgressCallback,
)


def _can_import_gtk(python: Path) -> tuple[bool, str]:
    script = (
        "import gi; "
        "gi.require_version('Gtk', '4.0'); "
        "gi.require_version('Adw', '1'); "
        "from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango"
    )
    result = install_module._run_quiet(
        [str(python), "-c", script],
        timeout=30,
        clean_env=True,
    )
    if result.returncode == 0:
        return True, ""
    detail = (result.stderr or result.stdout or "").strip()
    return False, detail[-1000:]

def app_restart_supported() -> bool:
    """True when the private env can run the GTK application."""

    python = env_python()
    if not python.is_file():
        return False
    try:
        ok, _detail = _can_import_gtk(python)
    except InstallError:
        return False
    return ok

def reexec(module: str, argv: Sequence[str]) -> NoReturn:
    """Replace this process with the private environment's interpreter."""

    root = default_env_dir()
    python = env_python(root)
    if not python.is_file():
        raise MlEnvError(f"private ML environment is missing: {root}")

    if module == "cis":
        try:
            gtk_ok, detail = _can_import_gtk(python)
        except InstallError as exc:
            raise MlEnvError(
                f"cannot check GTK support in {python}: {exc}"
            ) from exc
        if not gtk_ok:
            raise MlEnvError(
                "the private ML environment cannot import GTK/gi"
                + (f":\n{detail}" if detail else ".")
            )

    env = os.environ.copy()
    env[REEXEC_VAR] = "1"
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    package_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = package_root

    command = [str(python), "-m", module, *argv]
    log("re-exec: " + " ".join(command))
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    try:
        os.execve(str(python), command, env)
    except OSError as exc:
        raise MlEnvError(f"cannot restart into {python}: {exc}") from exc
    raise AssertionError("os.execve returned unexpectedly")

def reexec_if_ready(module: str, argv: Sequence[str]) -> bool:
    """Re-exec when the private environment is ready.

    Returns ``False`` when the caller should continue in the current
    interpreter (because the packages are already available or because a
    restart would loop).
    """

    if status.current_ready():
        return False
    if status.reexec_attempted():
        return False
    if not status.env_usable_for_host(write_marker=True):
        return False
    reexec(module, argv)
    return True

def ensure_ml(
    *,
    module: str,
    argv: Sequence[str],
    auto: bool | None = None,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> None:
    """Make the ML runtime available for a command, installing if needed."""

    current = status.probe()
    if status.current_ready():
        return
    missing = ", ".join(dep.module for dep in current.missing)
    if not missing:
        missing = "installed versions do not satisfy requirements"
    if status.reexec_attempted():
        raise MissingMlDependency(
            "image recognition is still unavailable after restarting into "
            "the private environment.\n"
            f"Missing: {missing}\n" + status.install_hint()
        )
    if status.env_usable_for_host(write_marker=True):
        reexec(module, argv)

    if auto is None:
        auto = status.auto_install_enabled()
    if not auto:
        raise MissingMlDependency(
            f"image recognition dependencies are missing: {missing}.\n"
            + status.install_hint()
        )

    install_module.install(progress=progress, cancel=cancel)
    reexec(module, argv)
