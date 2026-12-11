"""Toolkit-free core: image discovery and ordering.

Nothing in this module imports GTK, so it can be tested in a headless
environment.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

APP_NAME = "fanart-sort"
APP_DISPLAY_NAME = "Fanart Sorter"
APP_ID = "io.github.fanartsort.FanartSorter"
VERSION = "0.6.0"

IMAGE_EXTS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".jpe",
        ".jfif",
        ".png",
        ".gif",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".avif",
    }
)

_NUMBER_RE = re.compile(r"(\d+)")


def natural_key(name: str) -> tuple:
    """Sort key that puts ``a2`` before ``a10``.

    Text is compared case-insensitively; digit runs are compared as numbers.
    """

    key: list[tuple[int, object]] = []
    for part in _NUMBER_RE.split(name):
        if not part:
            continue
        if part.isdigit():
            key.append((0, int(part)))
        else:
            key.append((1, part.casefold()))
    return tuple(key)


def resolve_path(path: Path) -> Path:
    """Resolve *path* for comparisons, tolerating filesystem errors.

    Missing paths are still resolved (non-strict), but a symlink loop, an
    unavailable mount, or an unusable path can raise ``OSError``,
    ``RuntimeError`` or ``ValueError``.  In that case the original path is
    returned so the caller can keep comparing what it knows.
    """

    try:
        return Path(path).resolve()
    except (OSError, RuntimeError, ValueError):
        return Path(path)


def is_within(path: Path, root: Path) -> bool:
    """True when *path* is *root* or one of its descendants.

    Both paths are resolved with :func:`resolve_path` first, so symlinks and
    ``..`` components compare consistently while an unusable path still falls
    back to the unresolved value instead of raising.
    """

    path = resolve_path(Path(path))
    root = resolve_path(Path(root))
    return path == root or root in path.parents


def resolve_path_input(text: str, base: Path) -> Path:
    """Resolve a user-typed folder path against *base*.

    Surrounding whitespace is ignored, ``~`` is expanded, and relative paths
    are resolved against *base*.  ``ValueError`` is raised for empty input or
    a home directory that cannot be expanded.
    """

    text = text.strip()
    if not text:
        raise ValueError("Folder path can't be empty.")
    try:
        path = Path(text).expanduser()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Can't expand that path: {exc}") from exc
    if not path.is_absolute():
        path = Path(base) / path
    return resolve_path(path)


def has_visible_subfolder(folder: Path) -> bool:
    """True when *folder* directly contains a non-hidden subdirectory.

    A symlink that resolves back to *folder* does not count: expanding it
    would only show the same listing again.  The scan stops at the first
    other match.  Unreadable or missing folders return ``False`` instead of
    raising, which keeps the folder tree usable.
    """

    try:
        resolved_folder = folder.resolve()
    except (OSError, RuntimeError, ValueError):
        resolved_folder = None

    def resolves_to_folder(entry: Path) -> bool:
        if resolved_folder is None:
            return False
        try:
            return entry.resolve() == resolved_folder
        except (OSError, RuntimeError, ValueError):
            return False

    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                try:
                    if not entry.is_dir():
                        continue
                except OSError:
                    continue
                path = getattr(entry, "path", None)
                if path is not None and resolves_to_folder(Path(path)):
                    continue
                return True
    except OSError:
        return False
    return False


def is_image(path: Path) -> bool:
    """True for a visible file with a supported image extension."""

    return (
        not path.name.startswith(".")
        and path.suffix.lower() in IMAGE_EXTS
        and path.is_file()
    )


def find_images(folder: Path) -> list[Path]:
    """Return the images directly inside *folder*, in natural order.

    Hidden files and subdirectories are ignored. ``OSError`` is propagated so
    the caller can report an unreadable folder.
    """

    images = [entry for entry in folder.iterdir() if is_image(entry)]
    images.sort(key=lambda path: natural_key(path.name))
    return images


def find_images_recursive(
    folder: Path,
    *,
    errors: list[str] | None = None,
    cancel: threading.Event | None = None,
    skip_dir: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """Return every visible image below *folder*, in natural order.

    Hidden files and directories are ignored, and symlinked directories are
    not followed.  When *errors* is provided, unreadable subdirectories are
    recorded there and the walk continues with readable siblings; otherwise
    the first ``OSError`` is raised.  *skip_dir* can prune a directory (and
    everything below it) before it is visited.  Setting *cancel* aborts the
    walk with ``InterruptedError``.
    """

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    def on_error(error: OSError) -> None:
        if errors is not None:
            errors.append(f"{folder}: {error}")
            return
        raise error

    images: list[Path] = []
    for root, dirs, files in os.walk(
        folder, onerror=on_error, followlinks=False
    ):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("image discovery cancelled")
        dirs[:] = sorted(
            (
                name
                for name in dirs
                if not name.startswith(".")
                and (
                    skip_dir is None
                    or not skip_dir(Path(root) / name)
                )
            ),
            key=natural_key,
        )
        for name in files:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("image discovery cancelled")
            path = Path(root) / name
            if is_image(path):
                images.append(path)

    images.sort(
        key=lambda path: tuple(
            natural_key(part) for part in path.relative_to(folder).parts
        )
    )
    return images


def find_folders(root: Path, exclude: Path | None = None) -> list[Path]:
    """Return the visible subfolders of *root*, in natural order.

    *exclude* is skipped when it is one of the subfolders (this keeps the
    folder being sorted from appearing as a destination).  A child that
    resolves back to *root* is also skipped, so a self-referential symlink
    cannot make the root itself look like a destination. ``OSError`` is
    propagated so the caller can report an unreadable folder.
    """

    excluded = exclude.resolve() if exclude is not None else None
    try:
        resolved_root: Path | None = root.resolve()
    except (OSError, RuntimeError, ValueError):
        resolved_root = None

    def resolves_to_root(entry: Path) -> bool:
        if resolved_root is None:
            return False
        try:
            return entry.resolve() == resolved_root
        except (OSError, RuntimeError, ValueError):
            return False

    folders = [
        entry
        for entry in root.iterdir()
        if not entry.name.startswith(".")
        and entry.is_dir()
        and (excluded is None or entry.resolve() != excluded)
        and not resolves_to_root(entry)
    ]
    folders.sort(key=lambda path: natural_key(path.name))
    return folders


def find_folders_recursive(root: Path, exclude: Path | None = None) -> list[Path]:
    """Return every visible folder below *root* in depth-first order.

    Children are visited in natural order (``a2`` before ``a10``) and a
    folder is listed before its own children.  Hidden folders and
    non-directories are skipped.  *exclude* and its whole subtree are skipped
    so the folder being sorted never appears as a destination, even when it
    is nested below *root*.

    Symlinked directories are followed, but a resolved folder is visited at
    most once.  That keeps self-referential, ancestor, and mutually-linked
    symlinks from looping or producing duplicate rows.  An unreadable *root*
    raises ``OSError`` so the caller can report it; an unreadable subfolder is
    still listed, but its subtree is skipped and the walk continues.
    """

    root = Path(root)
    excluded = resolve_path(Path(exclude)) if exclude is not None else None
    try:
        resolved_root = root.resolve()
    except (OSError, RuntimeError, ValueError):
        resolved_root = root

    visited: set[Path] = {resolved_root}
    folders: list[Path] = []

    def sorted_entries(folder: Path) -> list[os.DirEntry[str]]:
        with os.scandir(folder) as iterator:
            entries = list(iterator)
        entries.sort(key=lambda entry: natural_key(entry.name))
        return entries

    def walk(folder: Path, entries: list[os.DirEntry[str]]) -> None:
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if not entry.is_dir(follow_symlinks=True):
                    continue
            except OSError:
                continue

            path = Path(entry.path)
            resolved = resolve_path(path)
            if excluded is not None and (
                resolved == excluded or excluded in resolved.parents
            ):
                continue
            if resolved in visited:
                continue
            visited.add(resolved)
            folders.append(path)

            try:
                children = sorted_entries(path)
            except OSError:
                # List the unreadable folder itself (like find_folders), but
                # skip its subtree because it cannot be searched.
                continue

            walk(path, children)

    # Unlike a nested folder, an unreadable root is always reported.
    walk(root, sorted_entries(root))
    return folders


def validate_folder_name(name: str) -> str:
    """Return *name* stripped, or raise ``ValueError`` if it is not a usable
    single folder name.

    Only one path component is allowed, so names may not contain ``/`` or
    ``NUL``, may not be ``.`` or ``..``, and may not start with ``.`` (hidden
    folders are not shown by the app).
    """

    name = name.strip()
    if not name:
        raise ValueError("Folder name can't be empty.")
    if name in (".", ".."):
        raise ValueError("That isn't a valid folder name.")
    if name.startswith("."):
        raise ValueError("Folder names can't start with a dot.")
    if "/" in name or "\0" in name:
        raise ValueError("Folder names can't contain '/'.")
    return name


def create_folder(root: Path, name: str) -> Path:
    """Create the single subfolder *name* inside *root* and return its path.

    ``ValueError`` is raised for invalid names and ``FileExistsError`` when
    the folder already exists. Other ``OSError`` values are propagated.
    """

    name = validate_folder_name(name)
    folder = root / name
    folder.mkdir()
    return folder


def unique_destination(folder: Path, filename: str) -> Path:
    """Return a path in *folder* for *filename* that does not exist yet.

    ``pic.jpg`` becomes ``pic (2).jpg``, ``pic (3).jpg``, and so on. Existing
    files are never overwritten.
    """

    candidate = folder / filename
    if not os.path.lexists(candidate):
        return candidate

    stem, suffix = os.path.splitext(filename)
    counter = 2
    while True:
        candidate = folder / f"{stem} ({counter}){suffix}"
        if not os.path.lexists(candidate):
            return candidate
        counter += 1


def move_image(source: Path, target_folder: Path) -> Path:
    """Move *source* into *target_folder* without overwriting anything.

    Returns the path the image ended up at. ``OSError`` is raised if the file
    or destination disappeared or the move is not permitted.
    """

    if not source.is_file():
        raise FileNotFoundError(f"Image no longer exists: {source}")
    if not target_folder.is_dir():
        raise NotADirectoryError(f"Destination no longer exists: {target_folder}")

    destination = unique_destination(target_folder, source.name)
    shutil.move(os.fspath(source), os.fspath(destination))
    return destination


@dataclass(frozen=True)
class MoveRecord:
    """One completed move, enough to undo it later."""

    source: Path
    destination: Path


def undo_move(record: MoveRecord) -> Path:
    """Move a sorted image back to where it came from.

    The original filename is restored when it is free; otherwise a numbered
    name is used. Returns the path the image was restored to.
    """

    if not record.destination.is_file():
        raise FileNotFoundError(
            f"Moved file no longer exists: {record.destination}"
        )

    source_folder = record.source.parent
    if not source_folder.is_dir():
        raise NotADirectoryError(
            f"Original folder no longer exists: {source_folder}"
        )

    restored = unique_destination(source_folder, record.source.name)
    shutil.move(os.fspath(record.destination), os.fspath(restored))
    return restored


def matches_query(name: str, query: str) -> bool:
    """True when every whitespace-separated token in *query* occurs in *name*.

    Matching is case-insensitive; an empty query matches everything.
    """

    tokens = query.casefold().split()
    if not tokens:
        return True
    folded = name.casefold()
    return all(token in folded for token in tokens)
