"""Small GTK-free preference store for Fanart Sorter.

Settings live in a single JSON file below ``$XDG_CONFIG_HOME`` (or
``~/.config``).  Loading is deliberately forgiving: a missing, unreadable,
corrupt, or wrongly typed file falls back to defaults instead of breaking the
app.  Unknown keys - for example ones written by an older version - are
ignored rather than treated as corruption.  Saving creates the parent
directory and replaces the file atomically.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    """User-visible preferences that persist between runs.

    There are no user-visible preferences at the moment.  The class is kept
    (and still round-trips through the settings file) so future options have
    an obvious home and old files continue to load.
    """


def default_settings_path() -> Path:
    """Return the settings file, honouring ``XDG_CONFIG_HOME``.

    Per the XDG base-directory spec a relative ``XDG_CONFIG_HOME`` is ignored
    and the home-directory fallback is used instead.
    """

    config_home = os.environ.get("XDG_CONFIG_HOME")
    base: Path | None = None
    if config_home:
        candidate = Path(config_home).expanduser()
        if candidate.is_absolute():
            base = candidate
    if base is None:
        base = Path.home() / ".config"
    return base / "fanart-sort" / "settings.json"


def _resolved_path(path: Path | None) -> Path:
    return (
        Path(path).expanduser()
        if path is not None
        else default_settings_path()
    )


def load_settings(path: Path | None = None) -> Settings:
    """Load settings, returning defaults for anything unusable."""

    try:
        target = _resolved_path(path)
    except (OSError, RuntimeError, ValueError):
        return Settings()
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError, ValueError):
        return Settings()
    try:
        data = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return Settings()
    if not isinstance(data, dict):
        return Settings()
    # Every key is currently unknown; a well-formed object simply means the
    # file is usable, so old settings load as defaults instead of failing.
    return Settings()


def save_settings(
    settings: Settings, path: Path | None = None
) -> None:
    """Atomically write *settings*, creating the parent directory."""

    target = _resolved_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {}
    temporary = target.with_name(
        f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
