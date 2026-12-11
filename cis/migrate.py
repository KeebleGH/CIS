"""Move user data from the old Fanart Sorter locations to CIS paths.

Migration runs once at startup, before the ML environment or preferences are
used.  Every step is best-effort: an unreadable path or a failed rename is
ignored so the app still starts, and existing CIS data is never overwritten.
The old files are only removed when they were moved successfully; anything
that could not be moved is left in place.

The installer owns ``installed.json``, so it is deliberately not touched here.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import ml_env
from .preferences import default_settings_path

LEGACY_NAME = "fanart-sort"
LEGACY_MARKER_NAME = ".fanartsort-ml-ready.json"


def _xdg_dir(variable: str, fallback: str) -> Path:
    value = os.environ.get(variable)
    if value:
        return Path(value).expanduser()
    return Path.home() / fallback


def _path_exists(path: Path) -> bool:
    return os.path.lexists(path)


def _env_override(variable: str) -> bool:
    return bool(os.environ.get(variable))


def _migrate_settings() -> None:
    try:
        new = default_settings_path()
    except (OSError, RuntimeError, ValueError):
        return
    legacy = new.parent.parent / LEGACY_NAME / "settings.json"
    if _path_exists(new) or not legacy.is_file():
        return
    try:
        new.parent.mkdir(parents=True, exist_ok=True)
        os.replace(legacy, new)
    except OSError:
        pass


def _migrate_cache() -> None:
    if any(
        _env_override(name)
        for name in (
            "CIS_MODEL_DIR",
            "FANART_SORT_MODEL_DIR",
            "CIS_EMBEDDING_DIR",
            "FANART_SORT_EMBEDDING_DIR",
        )
    ):
        return
    base = _xdg_dir("XDG_CACHE_HOME", ".cache")
    legacy = base / LEGACY_NAME
    new = base / "cis"
    if not _path_exists(legacy):
        return
    if not _path_exists(new):
        try:
            new.parent.mkdir(parents=True, exist_ok=True)
            os.replace(legacy, new)
        except OSError:
            pass
        return
    try:
        entries = list(legacy.iterdir())
    except OSError:
        return
    if not new.is_dir():
        return
    for entry in entries:
        target = new / entry.name
        if _path_exists(target):
            continue
        try:
            os.replace(entry, target)
        except OSError:
            continue


def _migrate_ml_env() -> None:
    if _env_override("CIS_ML_ENV") or _env_override("FANART_SORT_ML_ENV"):
        return
    base = _xdg_dir("XDG_DATA_HOME", ".local/share")
    legacy = base / LEGACY_NAME / "ml-venv"
    new = base / "cis" / "ml-venv"
    if not legacy.is_dir() or _path_exists(new):
        return
    try:
        new.parent.mkdir(parents=True, exist_ok=True)
        os.replace(legacy, new)
    except OSError as exc:
        ml_env.log(f"could not move {legacy} to {new}: {exc}")
        os.environ.setdefault("CIS_ML_ENV", str(legacy))
        return
    old_marker = new / LEGACY_MARKER_NAME
    new_marker = new / ml_env.MARKER_NAME
    if old_marker.is_file() and not _path_exists(new_marker):
        try:
            os.replace(old_marker, new_marker)
        except OSError:
            pass


def migrate_legacy_paths() -> None:
    """Move legacy Fanart Sorter data into the CIS locations.

    Safe to call on every launch: a missing legacy path is a no-op and a
    second call finds nothing left to move.  Failures never propagate.
    """

    for step in (_migrate_settings, _migrate_cache, _migrate_ml_env):
        try:
            step()
        except Exception:  # noqa: BLE001 - migration must never break startup
            pass
