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

    Folder filters are stored as absolute path strings.  Excluded folders are
    never scanned by CLIP; included folders re-enable a subfolder that would
    otherwise be covered by an exclusion.  Order is preserved and duplicates
    are ignored.  The last source and destination folders are also stored so
    the next run can reopen them.
    """

    clip_include_folders: tuple[str, ...] = ()
    clip_exclude_folders: tuple[str, ...] = ()
    last_source_folder: str | None = None
    last_dest_folder: str | None = None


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


def _folder_list(value: object) -> tuple[str, ...]:
    """Return a deduplicated tuple from a JSON folder list, or default to ()."""

    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        return ()
    folders: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not item or item in seen:
            continue
        seen.add(item)
        folders.append(item)
    return tuple(folders)


def _optional_folder(value: object) -> str | None:
    """Return a non-empty path string, or None for anything unusable."""

    if not isinstance(value, str) or not value:
        return None
    return value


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
    # Unknown keys - for example ones written by an older version - are
    # ignored.  Each known key falls back to its own default when malformed,
    # so one bad list cannot discard an otherwise usable file.
    return Settings(
        clip_include_folders=_folder_list(
            data.get("clip_include_folders")
        ),
        clip_exclude_folders=_folder_list(
            data.get("clip_exclude_folders")
        ),
        last_source_folder=_optional_folder(
            data.get("last_source_folder")
        ),
        last_dest_folder=_optional_folder(data.get("last_dest_folder")),
    )


def save_settings(
    settings: Settings, path: Path | None = None
) -> None:
    """Atomically write *settings*, creating the parent directory."""

    target = _resolved_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "clip_include_folders": list(settings.clip_include_folders),
        "clip_exclude_folders": list(settings.clip_exclude_folders),
        "last_source_folder": settings.last_source_folder,
        "last_dest_folder": settings.last_dest_folder,
    }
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
