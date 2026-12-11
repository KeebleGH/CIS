"""The suggested-folders sidebar and its update pipeline."""

from __future__ import annotations

from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import GLib, Gtk, Pango

from .. import ml_env
from ..core import is_within, resolve_path
from ..model_catalog import human_size
from ..suggestions import (
    PHASE_ERROR,
    PHASE_LOADING_MODEL,
    PHASE_MODEL_MISSING,
    PHASE_QUERY_ERROR,
    PHASE_READY,
    PHASE_RUNTIME_MISSING,
    PHASE_SCANNING,
    SUGGESTION_LIMIT,
    SuggestionMatch,
    SuggestionUpdate,
)

class _SuggestionPanelMixin:
    """The suggested-folders sidebar and its update pipeline.

    Suggestion updates arrive from a controller worker thread and are
    applied on the GTK thread.
    """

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
