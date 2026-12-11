"""Headless tests for the suggestion-update filtering in the GTK window.

A display is not needed: the filtering method only touches the attributes we
install on an uninitialised window instance.
"""

import inspect
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import gi

    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Gdk, Gio, GLib
    import fanartsort.window as window_module
    from fanartsort.window import MainWindow
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    window_module = None  # type: ignore[assignment]
    MainWindow = None  # type: ignore[assignment]

from fanartsort.core import MoveRecord, find_images, resolve_path
from fanartsort.preferences import Settings
from fanartsort.suggestions import (
    PHASE_ERROR,
    PHASE_LOADING_MODEL,
    PHASE_MODEL_MISSING,
    PHASE_READY,
    SUGGESTION_LIMIT,
    SuggestionMatch,
    SuggestionUpdate,
)


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class SuggestionUpdateFilterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.query = self.root / "source" / "q1.jpg"
        self.query.parent.mkdir()
        self.query.write_bytes(b"query")
        self.folder_a = self.root / "dest" / "A"
        self.folder_b = self.root / "dest" / "B"
        self.folder_a.mkdir(parents=True)
        self.folder_b.mkdir()

        self.window = MainWindow.__new__(MainWindow)
        self.window._closed = False
        self.window._last_suggestion_update = None
        self.window._suggestion_min_sequence = 0
        self.window.images = [self.query]
        self.window.index = 0
        self.window.folder = self.query.parent
        self.window.dest_root = self.folder_a.parent
        self.window._dest_folders = [self.folder_a]
        self.window.stack = SimpleNamespace(
            get_visible_child_name=lambda: "viewer"
        )
        self.rendered = []
        self.window._render_suggestion_update = (
            lambda update, matches: self.rendered.append((update, matches))
        )

    def update(self, *, query=None, folder=None, sequence=1):
        matches = ()
        if folder is not None:
            matches = (
                SuggestionMatch(folder=folder, score=0.9),
            )
        return SuggestionUpdate(
            phase=PHASE_READY,
            query=self.query if query is None else query,
            matches=matches,
            sequence=sequence,
        )

    def apply(self, update):
        return MainWindow._apply_suggestion_update(self.window, update)

    def test_accepts_update_for_current_image_and_folder(self):
        update = self.update(folder=self.folder_a, sequence=2)

        self.assertFalse(self.apply(update))
        self.assertEqual(len(self.rendered), 1)
        self.assertIs(self.window._last_suggestion_update, update)

    def test_caps_rendered_matches_at_the_suggestion_limit(self):
        folders = []
        for index in range(SUGGESTION_LIMIT + 1):
            folder = self.root / "dest" / f"Extra{index}"
            folder.mkdir()
            folders.append(folder)
        self.window._dest_folders = folders
        update = SuggestionUpdate(
            phase=PHASE_READY,
            query=self.query,
            matches=tuple(
                SuggestionMatch(
                    folder=folder, score=0.9 - index * 0.01
                )
                for index, folder in enumerate(folders)
            ),
            sequence=2,
        )

        self.assertFalse(self.apply(update))

        rendered_matches = self.rendered[-1][1]
        self.assertEqual(len(rendered_matches), SUGGESTION_LIMIT)
        self.assertEqual(
            [match.folder for match in rendered_matches], folders[:-1]
        )

    def test_rejects_update_for_another_image(self):
        other = self.root / "source" / "q2.jpg"
        other.write_bytes(b"other")
        update = self.update(query=other, folder=self.folder_a)

        self.assertFalse(self.apply(update))
        self.assertEqual(self.rendered, [])

    def test_rejects_match_from_a_previous_destination_root(self):
        old_leaf = self.root / "old-dest" / "Leaf"
        old_leaf.mkdir(parents=True)
        update = self.update(folder=old_leaf)

        self.assertFalse(self.apply(update))
        self.assertEqual(self.rendered, [])

    def test_accepts_nested_matches_inside_the_destination_tree(self):
        nested = self.folder_a / "Nested"
        nested.mkdir()
        update = SuggestionUpdate(
            phase=PHASE_READY,
            query=self.query,
            matches=(SuggestionMatch(folder=nested, score=0.9),),
            sequence=2,
        )

        self.assertFalse(self.apply(update))
        self.assertEqual(len(self.rendered), 1)
        self.assertEqual(
            [match.folder for match in self.rendered[0][1]], [nested]
        )

    def test_rejects_external_matches_even_when_destinations_are_nested(self):
        nested = self.folder_a / "Nested"
        nested.mkdir()
        external = self.root / "elsewhere" / "Leaf"
        external.mkdir(parents=True)
        update = SuggestionUpdate(
            phase=PHASE_READY,
            query=self.query,
            matches=(
                SuggestionMatch(folder=nested, score=0.9),
                SuggestionMatch(folder=external, score=0.8),
            ),
            sequence=2,
        )

        self.assertFalse(self.apply(update))
        self.assertEqual(self.rendered, [])

    def test_rejects_source_tree_and_root_ancestors(self):
        self.window.dest_root = self.root / "collection" / "dest"
        series = self.window.dest_root / "Series"
        series.mkdir(parents=True)
        self.window._dest_folders = [series]
        source = self.query.parent

        nested_source = source / "sub" / "Leaf"
        nested_source.mkdir(parents=True)
        rejected = (
            source,  # the source folder itself
            nested_source,  # inside the source subtree
            source.parent,  # an ancestor of the source folder
            self.window.dest_root,  # the destination root itself
            self.window.dest_root.parent,  # ancestor of the destination root
        )
        for folder in rejected:
            with self.subTest(folder=folder):
                self.assertFalse(
                    self.window._suggestion_matches_allowed(
                        (SuggestionMatch(folder=folder, score=0.5),)
                    )
                )

        accepted = series / "Tamsy"
        accepted.mkdir(parents=True)
        self.assertTrue(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=accepted, score=0.5),)
            )
        )

    def test_accepts_leaves_below_a_symlinked_destination_child(self):
        # The scanner resolves leaves, so a destination child that links to
        # another location produces candidates under its real target.  The
        # window must resolve the child too or it would drop the whole update.
        collection = self.root / "collection"
        art = self.root / "art"
        art.mkdir(parents=True)
        link = collection / "Link"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(art, target_is_directory=True)
        leaf = art / "Series" / "Tamsy"
        leaf.mkdir(parents=True)
        self.window.dest_root = collection
        self.window._dest_folders = [link]

        self.assertTrue(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=leaf, score=0.5),)
            )
        )

    def test_rejects_the_destination_root_even_from_a_self_link(self):
        self_link = self.window.dest_root / "Self"
        self_link.symlink_to(
            self.window.dest_root, target_is_directory=True
        )
        legitimate = self.window.dest_root / "Series"
        legitimate.mkdir()
        self.window._dest_folders = [self_link, legitimate]

        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=self.window.dest_root, score=0.9),)
            )
        )
        leaf = legitimate / "Tamsy"
        leaf.mkdir()
        self.assertTrue(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=leaf, score=0.8),)
            )
        )

    def test_rejects_source_tree_nested_under_an_allowed_destination(self):
        # Put the source inside a known destination child so the allowed-root
        # rule cannot be what rejects it; only the source checks can.
        source = self.folder_a / "Unsorted"
        source.mkdir()
        query = source / "q1.jpg"
        query.write_bytes(b"query")
        self.window.folder = source
        self.window.images = [query]
        self.window.index = 0

        rejected = (
            self.folder_a,  # source ancestor, still an allowed root
            source,  # the source folder itself
            source / "sub",  # inside the source subtree
        )
        for folder in rejected:
            with self.subTest(folder=folder):
                self.assertFalse(
                    self.window._suggestion_matches_allowed(
                        (SuggestionMatch(folder=folder, score=0.5),)
                    )
                )

        accepted = self.folder_a / "Other"
        accepted.mkdir()
        self.assertTrue(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=accepted, score=0.5),)
            )
        )

    def test_rejects_blocked_folders_unless_included(self):
        blocked = self.folder_a / "Private"
        included = blocked / "Allowed"
        included.mkdir(parents=True)
        sibling = blocked / "Other"
        sibling.mkdir()
        leaf = included / "Leaf"
        leaf.mkdir()

        self.window._settings = Settings(
            clip_exclude_folders=(str(blocked),)
        )
        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=sibling, score=0.5),)
            )
        )
        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=leaf, score=0.5),)
            )
        )

        self.window._settings = Settings(
            clip_exclude_folders=(str(blocked),),
            clip_include_folders=(str(included),),
        )
        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=sibling, score=0.5),)
            )
        )
        self.assertTrue(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=leaf, score=0.5),)
            )
        )

    def test_rejects_a_destination_sibling_not_listed_as_a_child(self):
        other = self.window.dest_root / "Other"
        other.mkdir()

        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=other, score=0.5),)
            )
        )

    def test_suggestion_parent_label_explains_nested_rows(self):
        direct = self.window.dest_root / "Tamsy"
        direct.mkdir()
        nested = self.window.dest_root / "gachiakuta" / "Tamsy"
        nested.mkdir(parents=True)
        stray = self.root / "elsewhere" / "Leaf"
        stray.mkdir(parents=True)

        self.assertIsNone(self.window._suggestion_parent_label(direct))
        self.assertEqual(
            self.window._suggestion_parent_label(nested), "gachiakuta"
        )
        # A stray folder outside the root should never reach the UI, but the
        # fallback still renders it without raising for stale data.
        self.assertEqual(
            self.window._suggestion_parent_label(stray),
            str(stray.parent),
        )

    def test_suggestion_parent_label_uses_the_symlinked_child_name(self):
        collection = self.root / "collection"
        art = self.root / "art"
        art.mkdir(parents=True)
        link = collection / "Link"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(art, target_is_directory=True)
        self.window.dest_root = collection
        self.window._dest_folders = [link]

        nested = art / "Series" / "Tamsy"
        nested.mkdir(parents=True)
        direct = art / "Other"
        direct.mkdir()

        self.assertEqual(
            self.window._suggestion_parent_label(nested), "Link/Series"
        )
        self.assertEqual(
            self.window._suggestion_parent_label(direct), "Link"
        )

    def test_empty_match_list_is_allowed(self):
        self.assertTrue(self.window._suggestion_matches_allowed(()))

    def test_malformed_matches_are_rejected_without_raising(self):
        malformed = (
            SuggestionMatch(folder=None, score=0.5),
            SuggestionMatch(folder=123, score=0.5),
            SimpleNamespace(folder=None),
            SimpleNamespace(),
        )
        for match in malformed:
            with self.subTest(match=match):
                self.assertFalse(
                    self.window._suggestion_matches_allowed((match,))
                )

    def test_malformed_snapshot_is_ignored_by_the_update_filter(self):
        update = SuggestionUpdate(
            phase=PHASE_READY,
            query=self.query,
            matches=(SimpleNamespace(folder=None),),
            sequence=2,
        )

        self.assertFalse(self.apply(update))
        self.assertEqual(self.rendered, [])

    def test_rejects_the_query_image_path(self):
        # Make the query a descendant of an allowed destination and remove the
        # source folder so only the explicit query check can reject it.
        self.window.dest_root = self.root
        self.window._dest_folders = [self.root]
        self.window.folder = None

        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=self.query, score=0.5),)
            )
        )

    def test_rejects_matches_without_a_destination_root(self):
        self.window.dest_root = None

        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=self.folder_a, score=0.5),)
            )
        )
        # Nothing to validate is still allowed (for example an empty scan).
        self.assertTrue(self.window._suggestion_matches_allowed(()))

    def test_resolves_symlinks_before_validating(self):
        source_link = self.root / "source-link"
        source_link.symlink_to(self.query.parent, target_is_directory=True)
        leaf = self.folder_a / "Series" / "Tamsy"
        leaf.mkdir(parents=True)
        leaf_link = self.root / "leaf-link"
        leaf_link.symlink_to(leaf, target_is_directory=True)

        self.assertFalse(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=source_link, score=0.9),)
            )
        )
        self.assertTrue(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=leaf_link, score=0.9),)
            )
        )

    def test_rejects_unresolvable_matches(self):
        with mock.patch.object(
            Path, "resolve", side_effect=OSError("symlink loop")
        ):
            self.assertFalse(
                self.window._suggestion_matches_allowed(
                    (SuggestionMatch(folder=self.folder_a, score=0.5),)
                )
            )

    def test_tolerates_a_folder_that_vanished(self):
        vanished = self.folder_a / "Gone"

        # Resolution is non-strict: a folder deleted between the scan and the
        # render is harmless here, and clicking it reports a move error.
        self.assertTrue(
            self.window._suggestion_matches_allowed(
                (SuggestionMatch(folder=vanished, score=0.5),)
            )
        )

    def test_parent_label_survives_resolution_failures(self):
        nested = self.window.dest_root / "gachiakuta" / "Tamsy"
        nested.mkdir(parents=True)

        with mock.patch.object(
            window_module, "resolve_path", side_effect=OSError("gone")
        ):
            self.assertEqual(
                self.window._suggestion_parent_label(nested),
                str(nested.parent),
            )

    def test_parent_label_handles_malformed_input(self):
        self.assertIsNone(self.window._suggestion_parent_label(None))
        self.assertIsNone(self.window._suggestion_parent_label(123))

    def test_rejects_out_of_order_update(self):
        newer = self.update(folder=self.folder_a, sequence=10)
        self.assertFalse(self.apply(newer))
        self.assertEqual(len(self.rendered), 1)

        older = self.update(folder=self.folder_a, sequence=9)
        self.assertFalse(self.apply(older))
        self.assertEqual(len(self.rendered), 1)
        self.assertIs(self.window._last_suggestion_update, newer)

        newest = self.update(folder=self.folder_a, sequence=11)
        self.assertFalse(self.apply(newest))
        self.assertEqual(len(self.rendered), 2)

    def test_rejects_updates_queued_before_a_panel_reset(self):
        self.window._suggestion_min_sequence = 7

        self.assertFalse(
            self.apply(self.update(folder=self.folder_a, sequence=7))
        )
        self.assertEqual(self.rendered, [])

        self.assertFalse(
            self.apply(self.update(folder=self.folder_a, sequence=8))
        )
        self.assertEqual(len(self.rendered), 1)

    def test_ignores_updates_when_not_viewing(self):
        self.window.stack = SimpleNamespace(
            get_visible_child_name=lambda: "empty"
        )

        self.assertFalse(self.apply(self.update(folder=self.folder_a)))
        self.assertEqual(self.rendered, [])

    def test_cancel_suggestions_forgets_the_pending_request(self):
        calls = []

        class FakeSuggestions:
            def clear_request(self):
                calls.append("clear")

            def cancel_scan(self):  # pragma: no cover - must not be used
                calls.append("cancel")

        self.window._suggestion_timer_id = None
        self.window._suggestions = FakeSuggestions()

        MainWindow._cancel_suggestions(self.window)

        self.assertEqual(calls, ["clear"])

    def test_refresh_dest_folders_clears_rows_when_the_root_is_unreadable(self):
        window = self.window
        window.dest_root = self.root / "dest"
        window.folder = self.query.parent
        window._dest_folders = [self.folder_a]
        window._dest_folders_deep = [self.folder_a]
        shown = []
        window.folders_count = SimpleNamespace(
            set_text=lambda text: shown.append(("count", text))
        )
        window.folder_empty = SimpleNamespace(
            set_text=lambda text: shown.append(("empty", text))
        )
        window.folder_stack = SimpleNamespace(
            set_visible_child_name=lambda name: shown.append(("stack", name))
        )
        tree_calls = []
        window.dest_tree = SimpleNamespace(
            set_root=lambda root, excluded: tree_calls.append(
                (root, excluded)
            )
        )
        restarted = []
        window._restart_suggestions_if_viewing = (
            lambda: restarted.append(True)
        )

        with mock.patch.object(
            window_module,
            "find_folders",
            side_effect=OSError(13, "permission denied"),
        ):
            MainWindow._refresh_dest_folders(window)

        self.assertEqual(window._dest_folders, [])
        self.assertEqual(window._dest_folders_deep, [])
        self.assertEqual(restarted, [True])
        self.assertEqual(tree_calls, [(None, self.query.parent)])
        self.assertIn(("count", "0"), shown)
        self.assertIn(("stack", "empty"), shown)
        self.assertTrue(
            any(
                kind == "empty" and "permission denied" in text
                for kind, text in shown
            )
        )


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class SuggestionScanTests(unittest.TestCase):
    class FakeSuggestions:
        def __init__(self, *, request_result=True):
            self.request_scan_calls = []
            self.relocations = []
            self.relocate_error = None
            self.is_maintaining = False
            self.last_update = None
            self.request_result = request_result

        def request_scan(self, query, **kwargs):
            self.request_scan_calls.append((query, kwargs))
            return self.request_result

        def relocate_cached_image(self, source, destination):
            self.relocations.append((Path(source), Path(destination)))
            if self.relocate_error is not None:
                raise self.relocate_error
            return True

        def clear_request(self):
            pass

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.dest = self.root / "dest"
        self.source.mkdir()
        self.dest.mkdir()
        self.query = self.source / "q1.jpg"
        self.query.write_bytes(b"query")

    def make_scan_window(self, suggestions):
        window = MainWindow.__new__(MainWindow)
        window._closed = False
        window._suggestion_timer_id = None
        window._suggestions = suggestions
        window.images = [self.query]
        window.index = 0
        window._dest_folders = []
        window.dest_root = self.dest
        window._clip_destructive_running = False
        window.stack = SimpleNamespace(
            get_visible_child_name=lambda: "viewer"
        )
        window.messages = []
        window._set_suggestion_message = window.messages.append
        window._show_suggestion_notice = window.messages.append
        return window

    def test_load_preferences_falls_back_to_defaults_on_failure(self):
        window = MainWindow.__new__(MainWindow)
        with mock.patch.object(
            window_module, "load_settings", side_effect=OSError("nope")
        ):
            with mock.patch.object(window_module.ml_env, "log"):
                MainWindow._load_preferences(window)

        self.assertEqual(window._settings, Settings())

    def test_load_preferences_populates_folder_filters(self):
        window = MainWindow.__new__(MainWindow)
        settings = Settings(
            clip_include_folders=("/photos/good",),
            clip_exclude_folders=("/photos",),
        )
        with mock.patch.object(
            window_module, "load_settings", return_value=settings
        ):
            MainWindow._load_preferences(window)

        self.assertIs(window._settings, settings)

    def test_save_preferences_swallows_write_errors(self):
        window = MainWindow.__new__(MainWindow)
        window._settings = Settings(
            clip_exclude_folders=("/photos",)
        )
        with mock.patch.object(
            window_module, "save_settings", side_effect=OSError("read-only")
        ):
            with mock.patch.object(window_module.ml_env, "log") as log:
                MainWindow._save_preferences(window)

        self.assertTrue(log.called)

    def test_save_preferences_writes_the_current_settings(self):
        window = MainWindow.__new__(MainWindow)
        window._settings = Settings(
            clip_include_folders=("/photos/good",),
            clip_exclude_folders=("/photos",),
        )
        with mock.patch.object(window_module, "save_settings") as save:
            MainWindow._save_preferences(window)

        save.assert_called_once_with(window._settings)

    def test_restart_only_schedules_while_viewing_an_image(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        scheduled = []
        window._schedule_suggestions = lambda: scheduled.append(True)

        MainWindow._restart_suggestions_if_viewing(window)
        self.assertEqual(scheduled, [True])

        window.stack = SimpleNamespace(
            get_visible_child_name=lambda: "empty"
        )
        MainWindow._restart_suggestions_if_viewing(window)
        self.assertEqual(scheduled, [True])

        window.stack = SimpleNamespace(
            get_visible_child_name=lambda: "viewer"
        )
        window.images = []
        MainWindow._restart_suggestions_if_viewing(window)
        self.assertEqual(scheduled, [True])

    def test_start_scan_requires_destination_folders(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)

        self.assertFalse(MainWindow._start_suggestion_scan(window))

        self.assertEqual(suggestions.request_scan_calls, [])
        self.assertEqual(
            window.messages, ["No destination folders to scan."]
        )

    def test_start_scan_forwards_destination_folders_and_filters(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        folder = self.dest / "Tamsy"
        folder.mkdir()
        window._dest_folders = [folder]

        self.assertFalse(MainWindow._start_suggestion_scan(window))

        self.assertEqual(len(suggestions.request_scan_calls), 1)
        query, kwargs = suggestions.request_scan_calls[0]
        self.assertEqual(query, self.query)
        self.assertEqual(kwargs["folders"], (folder,))
        self.assertTrue(kwargs["recursive"])
        self.assertEqual(kwargs["blocked_folders"], ())
        self.assertEqual(kwargs["included_folders"], ())
        self.assertEqual(
            set(kwargs),
            {
                "upcoming",
                "folders",
                "recursive",
                "blocked_folders",
                "included_folders",
            },
        )

    def test_start_scan_drops_excluded_destination_folders(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        blocked = self.dest / "A"
        kept = self.dest / "B"
        blocked.mkdir()
        kept.mkdir()
        window._dest_folders = [blocked, kept]
        window._settings = Settings(
            clip_exclude_folders=(str(blocked),)
        )

        self.assertFalse(MainWindow._start_suggestion_scan(window))

        _, kwargs = suggestions.request_scan_calls[0]
        self.assertEqual(kwargs["folders"], (kept,))
        self.assertEqual(kwargs["blocked_folders"], (blocked.resolve(),))
        self.assertEqual(kwargs["included_folders"], ())

    def test_start_scan_keeps_a_blocked_destination_with_an_included_tree(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        blocked = self.dest / "A"
        included = blocked / "Good"
        included.mkdir(parents=True)
        window._dest_folders = [blocked]
        window._settings = Settings(
            clip_exclude_folders=(str(blocked),),
            clip_include_folders=(str(included),),
        )

        self.assertFalse(MainWindow._start_suggestion_scan(window))

        _, kwargs = suggestions.request_scan_calls[0]
        self.assertEqual(kwargs["folders"], (blocked,))
        self.assertEqual(kwargs["blocked_folders"], (blocked.resolve(),))
        self.assertEqual(
            kwargs["included_folders"], (included.resolve(),)
        )

    def test_start_scan_reports_when_every_destination_is_excluded(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        first = self.dest / "A"
        second = self.dest / "B"
        first.mkdir()
        second.mkdir()
        window._dest_folders = [first, second]
        window._settings = Settings(
            clip_exclude_folders=(str(first), str(second))
        )

        self.assertFalse(MainWindow._start_suggestion_scan(window))

        self.assertEqual(suggestions.request_scan_calls, [])
        self.assertEqual(
            window.messages,
            ["All destination folders are excluded from CLIP."],
        )

    def test_start_scan_requires_a_destination_root(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        window.dest_root = None

        self.assertFalse(MainWindow._start_suggestion_scan(window))

        self.assertEqual(suggestions.request_scan_calls, [])
        self.assertEqual(
            window.messages,
            ["Choose a destination folder to get suggestions."],
        )

    def test_scheduling_with_destination_folders_schedules_the_scan(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        window._dest_folders = [self.dest / "Tamsy"]
        window._cancel_suggestions = lambda: None
        window._reset_suggestion_panel = lambda: None
        scheduled = []

        with mock.patch.object(
            window_module.GLib,
            "timeout_add",
            lambda delay, callback: scheduled.append((delay, callback)) or 42,
        ):
            MainWindow._schedule_suggestions(window)

        self.assertEqual(window._suggestion_timer_id, 42)
        self.assertEqual(scheduled, [(150, window._start_suggestion_scan)])

    def test_scheduling_requires_destination_folders(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        window._cancel_suggestions = lambda: None
        window._reset_suggestion_panel = lambda: None

        MainWindow._schedule_suggestions(window)

        self.assertIsNone(window._suggestion_timer_id)
        self.assertEqual(
            window.messages, ["No destination folders to scan."]
        )

    def test_scheduling_reports_all_excluded_destinations(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        blocked = self.dest / "A"
        blocked.mkdir()
        window._dest_folders = [blocked]
        window._settings = Settings(
            clip_exclude_folders=(str(blocked),)
        )
        window._cancel_suggestions = lambda: None
        window._reset_suggestion_panel = lambda: None
        scheduled = []

        with mock.patch.object(
            window_module.GLib,
            "timeout_add",
            lambda delay, callback: scheduled.append((delay, callback)) or 42,
        ):
            MainWindow._schedule_suggestions(window)

        self.assertIsNone(window._suggestion_timer_id)
        self.assertEqual(scheduled, [])
        self.assertEqual(
            window.messages,
            ["All destination folders are excluded from CLIP."],
        )

    def test_scheduling_requires_a_destination_root(self):
        suggestions = self.FakeSuggestions()
        window = self.make_scan_window(suggestions)
        window.dest_root = None
        window._cancel_suggestions = lambda: None
        window._reset_suggestion_panel = lambda: None
        scheduled = []

        with mock.patch.object(
            window_module.GLib,
            "timeout_add",
            lambda delay, callback: scheduled.append((delay, callback)) or 42,
        ):
            MainWindow._schedule_suggestions(window)

        self.assertIsNone(window._suggestion_timer_id)
        self.assertEqual(scheduled, [])
        self.assertEqual(
            window.messages,
            ["Choose a destination folder to get suggestions."],
        )

    def test_sidebar_header_has_no_all_folders_switch(self):
        source = inspect.getsource(MainWindow._build_suggestions_section)

        self.assertIn('"Suggested folders"', source)
        self.assertIn("suggestion_spinner", source)
        for absent in (
            '"All folders"',
            "Gtk.Switch()",
            '"state-set"',
            "_on_cache_suggestions_toggled",
            "cache_suggestions_switch",
        ):
            self.assertNotIn(absent, source)
        self.assertFalse(
            hasattr(window_module, "_CACHE_SUGGESTIONS_TOOLTIP")
        )

    def test_preferences_load_before_the_ui_is_built(self):
        source = inspect.getsource(MainWindow.__init__)

        self.assertLess(
            source.index("self._load_preferences()"),
            source.index("self._build_ui()"),
        )


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class ClipFolderFilterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / "photos"
        self.included = self.folder / "good"
        self.included.mkdir(parents=True)

    class FakeFilterRow:
        def __init__(self, title="", subtitle=""):
            self.title = title
            self.subtitle = subtitle
            self.activatable = None
            self.sensitive = None
            self.suffixes = []
            self.prefixes = []
            self.css_classes = []

        def set_activatable(self, value):
            self.activatable = value

        def set_subtitle(self, value):
            self.subtitle = value

        def set_sensitive(self, value):
            self.sensitive = value

        def add_suffix(self, widget):
            self.suffixes.append(widget)

        def add_prefix(self, widget):
            self.prefixes.append(widget)

        def add_css_class(self, name):
            self.css_classes.append(name)

    class FakeFilterButton:
        def __init__(self, label=None, icon_name=None):
            self.label = label
            self.icon_name = icon_name
            self.tooltip = None
            self.accessible_label = None
            self.css_classes = []
            self.handlers = []

        def add_css_class(self, name):
            self.css_classes.append(name)

        def set_tooltip_text(self, value):
            self.tooltip = value

        def update_property(self, _properties, values):
            self.accessible_label = values[0]

        def connect(self, signal, handler):
            self.handlers.append((signal, handler))

    class FakeFilterBox:
        def __init__(self):
            self.size_request = None

        def set_size_request(self, width, height):
            self.size_request = (width, height)

    class FakeFilterGroup:
        def __init__(self):
            self.children = []

        def add(self, child):
            self.children.append(child)

        def remove(self, child):
            self.children.remove(child)

    def make_rebuild_window(self, settings):
        window = MainWindow.__new__(MainWindow)
        window._settings = settings
        window._clip_folder_filters_group = self.FakeFilterGroup()
        window._clip_folder_filters_row = self.FakeFilterRow()
        window._clip_maintenance_running = False
        window._make_clip_action_row = (
            lambda title, subtitle, handler, **kwargs: self.FakeFilterRow(
                title=title, subtitle=subtitle
            )
        )
        return window

    def rebuild_filters(self, window):
        with mock.patch.multiple(
            window_module.Adw, ActionRow=self.FakeFilterRow
        ), mock.patch.multiple(
            window_module.Gtk,
            Button=self.FakeFilterButton,
            Box=self.FakeFilterBox,
        ):
            MainWindow._rebuild_clip_folder_filters(window)

    def make_window(self):
        window = MainWindow.__new__(MainWindow)
        window._closed = False
        window._settings = Settings()
        window.saved = []
        window._save_preferences = lambda: window.saved.append(
            window._settings
        )
        window._rebuild_clip_folder_filters = lambda: None
        window.rescans = []
        window.refresh_files = lambda: window.rescans.append(True)
        window.toasts = []
        window._toast = lambda message, timeout=2: window.toasts.append(
            message
        )
        window.maintenance_calls = []

        def start_maintenance(
            heading,
            work,
            done,
            *,
            destructive=False,
            on_error=None,
        ):
            window.maintenance_calls.append((heading, destructive))
            window.last_on_error = on_error
            done(work())

        window._start_clip_maintenance = start_maintenance
        window._clip_maintenance_running = False
        window._clip_destructive_running = False
        return window

    def test_adding_an_exclusion_persists_removes_cache_and_rescans(self):
        window = self.make_window()
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.folder
        )

        resolved = self.folder.resolve()
        self.assertEqual(
            window._settings.clip_exclude_folders, (str(resolved),)
        )
        self.assertEqual(window.saved, [window._settings])
        self.assertEqual(removed, [((resolved,), {})])
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(window.rescans, [True])

    def test_adding_an_inclusion_only_saves_and_rescans(self):
        window = self.make_window()
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda *args, **kwargs: removed.append(
                (args, kwargs)
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "include", self.included
        )

        self.assertEqual(
            window._settings.clip_include_folders,
            (str(self.included.resolve()),),
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(removed, [])
        self.assertEqual(window.maintenance_calls, [])
        self.assertEqual(window.rescans, [True])

    def test_adding_an_exclusion_keeps_the_included_cache_subtree(self):
        window = self.make_window()
        window._settings = Settings(
            clip_include_folders=(str(self.included.resolve()),)
        )
        calls = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: calls.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(
            calls,
            [
                (
                    (self.folder.resolve(),),
                    {"included_folders": (self.included.resolve(),)},
                )
            ],
        )
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(window.rescans, [True])

    def test_adding_an_exclusion_consumes_an_equal_exception(self):
        window = self.make_window()
        window._settings = Settings(
            clip_include_folders=(str(self.included.resolve()),)
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.included
        )

        resolved = self.included.resolve()
        self.assertEqual(
            window._settings.clip_exclude_folders, (str(resolved),)
        )
        self.assertEqual(window._settings.clip_include_folders, ())
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(removed, [((resolved,), {})])
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(window.rescans, [True])

    def test_duplicate_exclusion_consumes_a_leftover_equal_exception(self):
        window = self.make_window()
        resolved = self.included.resolve()
        window._settings = Settings(
            clip_exclude_folders=(str(resolved),),
            clip_include_folders=(str(resolved),),
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.included
        )

        self.assertEqual(
            window._settings.clip_exclude_folders, (str(resolved),)
        )
        self.assertEqual(window._settings.clip_include_folders, ())
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(removed, [((resolved,), {})])
        self.assertEqual(window.toasts, [])
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(window.rescans, [True])

    def test_duplicate_exclusion_keeps_ancestor_exception_override(self):
        window = self.make_window()
        excluded = self.included.resolve()
        ancestor = self.folder.resolve()
        window._settings = Settings(
            clip_exclude_folders=(str(excluded),),
            clip_include_folders=(str(excluded), str(ancestor)),
        )
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda *args, **kwargs: self.fail(
                "an ancestor exception must keep the subtree allowed"
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.included
        )

        self.assertEqual(
            window._settings.clip_exclude_folders, (str(excluded),)
        )
        self.assertEqual(
            window._settings.clip_include_folders, (str(ancestor),)
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(window.maintenance_calls, [])
        self.assertEqual(window.toasts, [])
        self.assertEqual(window.rescans, [True])

    def test_adding_an_exclusion_leaves_unrelated_exceptions_alone(self):
        window = self.make_window()
        other = self.root / "other-include"
        other.mkdir()
        window._settings = Settings(
            clip_include_folders=(str(other.resolve()),)
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(
            window._settings.clip_exclude_folders,
            (str(self.folder.resolve()),),
        )
        self.assertEqual(
            window._settings.clip_include_folders,
            (str(other.resolve()),),
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(
            removed,
            [
                (
                    (self.folder.resolve(),),
                    {"included_folders": (other.resolve(),)},
                )
            ],
        )
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(window.rescans, [True])

    def test_removing_an_inclusion_purges_the_newly_blocked_subtree(self):
        window = self.make_window()
        window._settings = Settings(
            clip_exclude_folders=(str(self.folder.resolve()),),
            clip_include_folders=(str(self.included.resolve()),),
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._remove_clip_filter_folder(
            window, "include", self.included
        )

        self.assertEqual(
            window._settings.clip_include_folders, ()
        )
        self.assertEqual(
            removed, [((self.folder.resolve(),), {})]
        )
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(window.rescans, [True])

    def test_removing_an_ancestor_inclusion_purges_the_exclusion(self):
        window = self.make_window()
        window._settings = Settings(
            clip_exclude_folders=(str(self.included.resolve()),),
            clip_include_folders=(str(self.folder.resolve()),),
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._remove_clip_filter_folder(
            window, "include", self.folder
        )

        self.assertEqual(window._settings.clip_include_folders, ())
        self.assertEqual(
            removed, [((self.included.resolve(),), {})]
        )
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(window.rescans, [True])

    def test_purge_failure_still_rescans(self):
        window = self.make_window()
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda *args, **kwargs: (
                _ for _ in ()
            ).throw(OSError("cache unavailable"))
        )
        errors = []

        def start_maintenance(
            heading,
            work,
            done,
            *,
            destructive=False,
            on_error=None,
        ):
            try:
                work()
            except Exception as exc:  # noqa: BLE001 - simulated finish
                errors.append(str(exc))
                if on_error is not None:
                    on_error(str(exc))

        window._start_clip_maintenance = start_maintenance

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(errors, ["cache unavailable"])
        self.assertEqual(window.rescans, [True])

    def test_filter_mutations_refuse_while_maintenance_runs(self):
        window = self.make_window()
        window._clip_maintenance_running = True
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda *args, **kwargs: self.fail(
                "cache must not be touched during maintenance"
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.folder
        )
        MainWindow._remove_clip_filter_folder(
            window, "include", self.included
        )

        self.assertEqual(window._settings, Settings())
        self.assertEqual(window.saved, [])
        self.assertEqual(window.maintenance_calls, [])
        self.assertEqual(window.rescans, [])
        self.assertEqual(
            window.toasts,
            [
                "Wait for CLIP maintenance to finish.",
                "Wait for CLIP maintenance to finish.",
            ],
        )

    def test_adding_the_same_folder_twice_is_ignored(self):
        window = self.make_window()
        resolved = str(self.folder.resolve())
        window._settings = Settings(
            clip_exclude_folders=(resolved,)
        )
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda *args, **kwargs: self.fail(
                "cache must not be touched for a duplicate"
            )
        )

        MainWindow._add_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(window.saved, [])
        self.assertEqual(window.rescans, [])
        self.assertEqual(
            window.toasts, ["Already in the excluded folders."]
        )

    def test_removing_an_exclusion_saves_and_rescans_without_cache_work(self):
        window = self.make_window()
        window._settings = Settings(
            clip_exclude_folders=(
                str(self.folder.resolve()),
                str(self.included.resolve()),
            )
        )
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda *args, **kwargs: self.fail(
                "removing an exclusion must not delete cache entries"
            )
        )

        MainWindow._remove_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(
            window._settings.clip_exclude_folders,
            (str(self.included.resolve()),),
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(window.maintenance_calls, [])
        self.assertEqual(window.rescans, [True])

    def test_removing_an_exclusion_cascades_to_its_exceptions(self):
        window = self.make_window()
        unrelated = self.root / "unrelated"
        unrelated.mkdir()
        window._settings = Settings(
            clip_exclude_folders=(str(self.folder.resolve()),),
            clip_include_folders=(
                str(self.included.resolve()),
                str(unrelated.resolve()),
            ),
        )
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda *args, **kwargs: self.fail(
                "removing an exclusion must not delete cache entries"
            )
        )

        MainWindow._remove_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(window._settings.clip_exclude_folders, ())
        self.assertEqual(
            window._settings.clip_include_folders,
            (str(unrelated.resolve()),),
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(window.maintenance_calls, [])
        self.assertEqual(window.rescans, [True])

    def test_removing_an_exclusion_purges_when_another_still_blocks(self):
        deeper = self.included / "deeper"
        deeper.mkdir()
        window = self.make_window()
        window._settings = Settings(
            clip_exclude_folders=(
                str(self.folder.resolve()),
                str(self.included.resolve()),
            ),
            clip_include_folders=(str(deeper.resolve()),),
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._remove_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(
            window._settings.clip_exclude_folders,
            (str(self.included.resolve()),),
        )
        self.assertEqual(window._settings.clip_include_folders, ())
        self.assertEqual(removed, [((self.included.resolve(),), {})])
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(window.rescans, [True])

    def test_removing_a_parent_exclusion_cascades_a_deep_exception(self):
        deeper = self.included / "deep"
        deeper.mkdir()
        window = self.make_window()
        window._settings = Settings(
            clip_exclude_folders=(
                str(self.folder.resolve()),
                str(self.included.resolve()),
            ),
            clip_include_folders=(str(deeper.resolve()),),
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._remove_clip_filter_folder(
            window, "exclude", self.folder
        )

        self.assertEqual(
            window._settings.clip_exclude_folders,
            (str(self.included.resolve()),),
        )
        self.assertEqual(window._settings.clip_include_folders, ())
        self.assertEqual(removed, [((self.included.resolve(),), {})])
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(window.rescans, [True])

    def test_removing_a_child_exclusion_purges_through_the_parent(self):
        deeper = self.included / "nested"
        deeper.mkdir()
        window = self.make_window()
        window._settings = Settings(
            clip_exclude_folders=(
                str(self.folder.resolve()),
                str(self.included.resolve()),
            ),
            clip_include_folders=(str(deeper.resolve()),),
        )
        removed = []
        window._suggestions = SimpleNamespace(
            remove_blocked_folders=lambda folders, **kwargs: removed.append(
                (tuple(folders), kwargs)
            )
        )

        MainWindow._remove_clip_filter_folder(
            window, "exclude", self.included
        )

        self.assertEqual(
            window._settings.clip_exclude_folders,
            (str(self.folder.resolve()),),
        )
        self.assertEqual(window._settings.clip_include_folders, ())
        self.assertEqual(removed, [((self.folder.resolve(),), {})])
        self.assertEqual(
            window.maintenance_calls,
            [("Couldn't update the embedding cache", True)],
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(window.rescans, [True])

    def test_exception_chooser_only_accepts_a_strict_subfolder(self):
        window = self.make_window()
        sibling = self.root / "sibling"
        sibling.mkdir()
        window._suggestions = SimpleNamespace()

        def finish_picker(path):
            gfile = SimpleNamespace(get_path=lambda: str(path))
            return SimpleNamespace(
                select_folder_finish=lambda _result: gfile
            )

        for picked in (self.folder, sibling):
            with self.subTest(picked=picked):
                window.toasts.clear()
                MainWindow._on_clip_exception_folder_chosen(
                    window,
                    self.folder.resolve(),
                    finish_picker(picked),
                    None,
                )
                self.assertEqual(
                    window.toasts,
                    [f"Choose a folder inside {self.folder.name}"],
                )
                self.assertEqual(
                    window._settings.clip_include_folders, ()
                )
                self.assertEqual(window.saved, [])
                self.assertEqual(window.rescans, [])

        window.toasts.clear()
        MainWindow._on_clip_exception_folder_chosen(
            window,
            self.folder.resolve(),
            finish_picker(self.included),
            None,
        )

        self.assertEqual(window.toasts, [])
        self.assertEqual(
            window._settings.clip_include_folders,
            (str(self.included.resolve()),),
        )
        self.assertEqual(len(window.saved), 1)
        self.assertEqual(window.rescans, [True])

    def test_shorten_home_only_rewrites_the_home_prefix(self):
        # _shorten_home compares against the *resolved* home (so a
        # symlinked HOME still shortens), so build the inputs the same
        # way production callers do: from resolved paths.
        home = resolve_path(Path.home())
        inside = home / "Pictures" / "fanart"

        self.assertEqual(
            MainWindow._shorten_home(str(inside)), "~/Pictures/fanart"
        )
        self.assertEqual(MainWindow._shorten_home(str(home)), "~")

        outside = str(home.parent / f"{home.name}-sibling")
        self.assertEqual(MainWindow._shorten_home(outside), outside)

    def test_shorten_home_resolves_a_symlinked_home(self):
        real_home = self.root / "real-home"
        real_home.mkdir()
        home_link = self.root / "home-link"
        home_link.symlink_to(real_home, target_is_directory=True)
        inside = real_home / "Pictures" / "fanart"
        outside = self.root / "real-home-sibling"

        with mock.patch.object(
            window_module.Path, "home", return_value=home_link
        ):
            self.assertEqual(
                MainWindow._shorten_home(str(inside)),
                "~/Pictures/fanart",
            )
            self.assertEqual(
                MainWindow._shorten_home(str(outside)), str(outside)
            )

    def test_rebuild_renders_exceptions_under_the_deepest_exclusion(self):
        parent = self.folder
        child = self.included
        deep = child / "nested"
        deep.mkdir()
        direct = parent / "other"
        direct.mkdir()
        orphan = self.root / "orphan"
        orphan.mkdir()
        legacy = self.root / "legacy"
        legacy.mkdir()
        window = self.make_rebuild_window(
            Settings(
                clip_exclude_folders=(
                    str(parent.resolve()),
                    str(child.resolve()),
                    str(legacy.resolve()),
                ),
                clip_include_folders=(
                    str(deep.resolve()),
                    str(orphan.resolve()),
                    str(direct.resolve()),
                    str(legacy.resolve()),
                ),
            )
        )

        self.rebuild_filters(window)

        rows = window._clip_folder_filters_group.children
        self.assertEqual(
            [row.title for row in rows],
            [
                "Exclude folder…",
                "photos",
                "other",
                "good",
                "nested",
                "legacy",
            ],
        )
        nested_rows = [row for row in rows if row.title == "nested"]
        self.assertEqual(len(nested_rows), 1)
        self.assertEqual(
            nested_rows[0].prefixes[0].size_request, (14, -1)
        )
        legacy_rows = [row for row in rows if row.title == "legacy"]
        self.assertEqual(len(legacy_rows), 1)
        self.assertEqual(legacy_rows[0].prefixes, [])
        self.assertNotIn("orphan", [row.title for row in rows])
        self.assertIn(
            str(orphan.resolve()),
            window._settings.clip_include_folders,
        )
        self.assertIn(
            str(legacy.resolve()),
            window._settings.clip_include_folders,
        )
        self.assertEqual(
            window._clip_folder_filters_row.subtitle,
            "3 folders excluded",
        )

    def test_rebuild_keeps_first_exclusion_for_equal_depth_ties(self):
        alias = self.root / "photos-alias"
        alias.symlink_to(self.folder, target_is_directory=True)
        deep = self.included / "deep"
        deep.mkdir()
        window = self.make_rebuild_window(
            Settings(
                clip_exclude_folders=(
                    str(self.folder.resolve()),
                    str(alias),
                ),
                clip_include_folders=(str(deep.resolve()),),
            )
        )

        self.rebuild_filters(window)

        self.assertEqual(
            [
                row.title
                for row in window._clip_folder_filters_group.children
            ],
            ["Exclude folder…", "photos", "deep", "photos"],
        )

    def test_rebuild_clears_rows_and_updates_empty_state_and_subtitle(self):
        parent = self.folder
        child = self.included
        window = self.make_rebuild_window(
            Settings(
                clip_exclude_folders=(
                    str(parent.resolve()),
                    str(child.resolve()),
                )
            )
        )

        self.rebuild_filters(window)
        first_rows = list(window._clip_folder_filters_group.children)
        self.assertEqual(
            [row.title for row in first_rows],
            ["Exclude folder…", "photos", "good"],
        )
        self.assertEqual(
            window._clip_folder_filters_row.subtitle,
            "2 folders excluded",
        )

        window._settings = Settings(
            clip_exclude_folders=(str(parent.resolve()),)
        )
        self.rebuild_filters(window)
        rows = window._clip_folder_filters_group.children
        self.assertEqual(
            [row.title for row in rows],
            ["Exclude folder…", "photos"],
        )
        for row in first_rows:
            self.assertNotIn(row, rows)
        self.assertEqual(
            window._clip_folder_filters_row.subtitle,
            "1 folder excluded",
        )

        window._settings = Settings()
        self.rebuild_filters(window)
        rows = window._clip_folder_filters_group.children
        self.assertEqual(
            [row.title for row in rows],
            ["Exclude folder…", "No folders excluded"],
        )
        empty = rows[1]
        self.assertFalse(empty.activatable)
        self.assertIn("dim-label", empty.css_classes)
        self.assertEqual(
            window._clip_folder_filters_row.subtitle,
            "No folders excluded",
        )

        self.rebuild_filters(window)
        self.assertEqual(
            [
                row.title
                for row in window._clip_folder_filters_group.children
            ],
            ["Exclude folder…", "No folders excluded"],
        )

    def test_except_button_is_wired_to_the_exception_chooser(self):
        window = self.make_rebuild_window(
            Settings(
                clip_exclude_folders=(str(self.folder.resolve()),)
            )
        )
        chosen = []
        window._choose_clip_exception_folder = chosen.append

        self.rebuild_filters(window)

        row = next(
            row
            for row in window._clip_folder_filters_group.children
            if row.title == "photos"
        )
        button = next(
            suffix for suffix in row.suffixes if suffix.label == "+ Except"
        )
        self.assertEqual(len(button.handlers), 1)
        signal, handler = button.handlers[0]
        self.assertEqual(signal, "clicked")
        handler(button)
        self.assertEqual(chosen, [self.folder.resolve()])

    def test_filter_chooser_reuses_the_folder_picker_pattern(self):
        source = inspect.getsource(
            MainWindow._choose_clip_filter_folder
        )

        self.assertIn("Gtk.FileDialog", source)
        self.assertIn("select_folder", source)
        self.assertIn("set_initial_folder", source)

    def test_exception_chooser_reuses_the_folder_picker_pattern(self):
        source = inspect.getsource(
            MainWindow._choose_clip_exception_folder
        )

        self.assertIn("Gtk.FileDialog", source)
        self.assertIn("select_folder", source)
        self.assertIn("set_initial_folder", source)


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class CacheRelocationTests(unittest.TestCase):
    class FakeSuggestions(SuggestionScanTests.FakeSuggestions):
        pass

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.dest = self.root / "dest"
        self.source.mkdir()
        self.dest.mkdir()
        self.image = self.source / "a.jpg"
        self.image.write_bytes(b"image")
        self.target = self.dest / "Tamsy"
        self.target.mkdir()

    def make_window(self, suggestions):
        window = MainWindow.__new__(MainWindow)
        window._closed = False
        window.folder = self.source
        window.images = [self.image]
        window.index = 0
        window.sorted_count = 0
        window._undo_stack = []
        window._suggestions = suggestions
        window._update_undo_button = lambda: None
        window._toast = lambda *args, **kwargs: None
        window._show_current = lambda: None
        window._show_sorted = lambda: None
        window.sidebar = SimpleNamespace(set_visible=lambda value: None)
        window.stack = SimpleNamespace(
            set_visible_child_name=lambda name: None
        )
        return window

    def test_move_relocates_the_cached_image(self):
        suggestions = self.FakeSuggestions()
        window = self.make_window(suggestions)

        MainWindow._move_to(window, self.target)

        destination = self.target / "a.jpg"
        self.assertTrue(destination.is_file())
        self.assertEqual(
            suggestions.relocations, [(self.image, destination)]
        )

    def test_move_survives_a_failing_relocation(self):
        suggestions = self.FakeSuggestions()
        suggestions.relocate_error = OSError("cache unavailable")
        window = self.make_window(suggestions)

        with mock.patch.object(window_module.ml_env, "log"):
            MainWindow._move_to(window, self.target)

        self.assertTrue((self.target / "a.jpg").is_file())
        self.assertEqual(
            window._undo_stack[-1].destination, self.target / "a.jpg"
        )

    def test_move_without_a_controller_does_not_crash(self):
        window = self.make_window(None)

        MainWindow._move_to(window, self.target)

        self.assertTrue((self.target / "a.jpg").is_file())

    def test_move_without_a_relocation_hook_does_not_crash(self):
        window = self.make_window(SimpleNamespace())

        MainWindow._move_to(window, self.target)

        self.assertTrue((self.target / "a.jpg").is_file())

    def test_move_to_a_nested_folder_uses_the_exact_path(self):
        suggestions = self.FakeSuggestions()
        window = self.make_window(suggestions)
        nested = self.dest / "gachiakuta" / "Tamsy"
        nested.mkdir(parents=True)

        MainWindow._move_to(window, nested)

        destination = nested / "a.jpg"
        self.assertTrue(destination.is_file())
        self.assertEqual(
            suggestions.relocations, [(self.image, destination)]
        )
        self.assertEqual(window._undo_stack[-1].destination, destination)

    def test_move_to_a_blocked_destination_skips_relocation(self):
        suggestions = self.FakeSuggestions()
        window = self.make_window(suggestions)
        window._settings = Settings(
            clip_exclude_folders=(str(self.target.resolve()),)
        )

        MainWindow._move_to(window, self.target)

        self.assertTrue((self.target / "a.jpg").is_file())
        self.assertEqual(suggestions.relocations, [])

    def test_failed_move_does_not_touch_the_cache(self):
        suggestions = self.FakeSuggestions()
        window = self.make_window(suggestions)
        window._refresh_dest_folders = lambda: None
        window._show_error = lambda heading, body: None
        missing = self.dest / "Vanished"

        MainWindow._move_to(window, missing)

        self.assertEqual(suggestions.relocations, [])
        self.assertTrue(self.image.is_file())
        self.assertEqual(window._undo_stack, [])

    def test_undo_relocates_the_cached_image_back(self):
        suggestions = self.FakeSuggestions()
        window = self.make_window(suggestions)
        target = self.dest / "Tamsy"
        target.mkdir(exist_ok=True)
        destination = target / "a.jpg"
        self.image.rename(destination)
        window.images = []
        window.sorted_count = 1
        window._undo_stack = [MoveRecord(self.image, destination)]

        MainWindow.undo_last(window)

        self.assertTrue(self.image.is_file())
        self.assertEqual(
            suggestions.relocations, [(destination, self.image)]
        )

    def test_undo_into_a_blocked_folder_skips_relocation(self):
        suggestions = self.FakeSuggestions()
        window = self.make_window(suggestions)
        window._settings = Settings(
            clip_exclude_folders=(str(self.source.resolve()),)
        )
        destination = self.target / "a.jpg"
        self.image.rename(destination)
        window.images = []
        window.sorted_count = 1
        window._undo_stack = [MoveRecord(self.image, destination)]

        MainWindow.undo_last(window)

        self.assertTrue(self.image.is_file())
        self.assertEqual(suggestions.relocations, [])

    def test_undo_survives_a_failing_relocation(self):
        suggestions = self.FakeSuggestions()
        suggestions.relocate_error = OSError("cache unavailable")
        window = self.make_window(suggestions)
        destination = self.target / "a.jpg"
        self.image.rename(destination)
        window.images = []
        window.sorted_count = 1
        window._undo_stack = [MoveRecord(self.image, destination)]

        with mock.patch.object(window_module.ml_env, "log"):
            MainWindow.undo_last(window)

        self.assertTrue(self.image.is_file())
        self.assertEqual(window._undo_stack, [])

    def test_undo_of_a_missing_file_does_not_relocate(self):
        suggestions = self.FakeSuggestions()
        window = self.make_window(suggestions)
        destination = self.target / "a.jpg"
        self.image.rename(destination)
        window.images = []
        window.sorted_count = 1
        window._undo_stack = [MoveRecord(self.image, destination)]
        destination.unlink()

        MainWindow.undo_last(window)

        self.assertEqual(suggestions.relocations, [])
        self.assertEqual(window._undo_stack, [])


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class SuggestionShortcutTests(unittest.TestCase):
    def setUp(self):
        self.folders = [
            Path(f"/tmp/dest/Character {index}")
            for index in range(SUGGESTION_LIMIT)
        ]
        self.moves = []
        self.window = MainWindow.__new__(MainWindow)
        self.window._suggestion_folders = list(self.folders)
        self.window.stack = SimpleNamespace(
            get_visible_child_name=lambda: "viewer"
        )
        self.window.get_focus = lambda: None
        self.window._move_to = lambda target: self.moves.append(target)

    def press(self, keyval, state=0):
        return MainWindow._on_key_pressed(
            self.window, None, keyval, 0, state
        )

    def test_number_keys_move_to_the_matching_suggestion(self):
        for offset, folder in enumerate(self.folders):
            with self.subTest(key=offset + 1):
                self.assertTrue(self.press(Gdk.KEY_1 + offset))
                self.assertEqual(self.moves[-1], folder)

        self.assertEqual(self.moves, self.folders)

    def test_number_keys_without_a_suggestion_are_harmless(self):
        self.window._suggestion_folders = self.folders[:3]

        for offset in (3, 4):
            with self.subTest(key=offset + 1):
                self.assertFalse(self.press(Gdk.KEY_1 + offset))

        self.assertEqual(self.moves, [])

    def test_number_keys_ignore_ctrl_alt_and_super(self):
        for modifier in (
            Gdk.ModifierType.CONTROL_MASK,
            Gdk.ModifierType.ALT_MASK,
            Gdk.ModifierType.SUPER_MASK,
        ):
            with self.subTest(modifier=modifier):
                self.assertFalse(self.press(Gdk.KEY_1, modifier))

        self.assertEqual(self.moves, [])


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class RefreshFilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.dest = self.root / "dest"
        self.source.mkdir()
        self.dest.mkdir()
        self.toasts = []
        self.errors = []
        self.shown = []
        self.visible_child = "viewer"
        self.sidebar_visible = True
        self.empty = {}

    def add_image(self, name):
        path = self.source / name
        path.write_bytes(b"image")
        return path

    def make_window(self, *, folder=None, images=None, index=0):
        window = MainWindow.__new__(MainWindow)
        window.folder = self.source if folder is None else folder
        window.images = (
            list(images) if images is not None else find_images(self.source)
        )
        window.index = index
        window.sorted_count = 0
        window.dest_root = self.dest
        window._dest_folders = []
        window._dest_error = None
        window._closed = False
        window._suggestion_timer_id = None
        window._suggestions = None
        window.folder_search = SimpleNamespace(get_text=lambda: "")
        window.folders_count = SimpleNamespace(
            set_text=lambda _text: None
        )
        window.folder_stack = SimpleNamespace(
            set_visible_child_name=lambda _name: None
        )
        window.dest_tree = SimpleNamespace(
            set_root=lambda _root, excluded: None
        )
        window._show_dest_empty = lambda _message: None
        window._restart_suggestions_if_viewing = lambda: None
        window._show_current = lambda: self.shown.append(
            (list(window.images), window.index)
        )
        window.sidebar = SimpleNamespace(
            set_visible=self.set_sidebar_visible
        )
        window.stack = SimpleNamespace(
            get_visible_child_name=lambda: self.visible_child,
            set_visible_child_name=self.set_visible_child,
        )
        window.empty_page = SimpleNamespace(
            set_icon_name=lambda value: self.empty.update(icon=value),
            set_title=lambda value: self.empty.update(title=value),
            set_description=lambda value: self.empty.update(
                description=value
            ),
        )
        window._toast = lambda message, timeout=2: self.toasts.append(
            message
        )
        window._show_error = lambda heading, body: self.errors.append(
            (heading, body)
        )
        window._refresh_clip_dialog = lambda: None
        return window

    def set_sidebar_visible(self, value):
        self.sidebar_visible = value

    def set_visible_child(self, name):
        self.visible_child = name

    def test_rescan_preserves_the_current_image_by_path(self):
        a = self.add_image("a.jpg")
        b = self.add_image("b.jpg")
        self.add_image("c.jpg")
        window = self.make_window(index=1)
        self.assertEqual(window.images[1], b)

        MainWindow.refresh_files(window)

        self.assertEqual(window.images[window.index], b)
        self.assertTrue(a.exists())
        self.assertEqual(self.shown[-1][1], window.images.index(b))

    def test_rescan_picks_up_newly_added_source_images(self):
        self.add_image("a.jpg")
        b = self.add_image("b.jpg")
        window = self.make_window(index=1)

        c = self.add_image("c.jpg")
        MainWindow.refresh_files(window)

        self.assertIn(c, window.images)
        self.assertEqual(window.images[window.index], b)
        self.assertEqual(self.visible_child, "viewer")
        self.assertTrue(self.sidebar_visible)

    def test_rescan_clamps_to_nearest_image_when_current_disappears(self):
        self.add_image("a.jpg")
        b = self.add_image("b.jpg")
        c = self.add_image("c.jpg")
        window = self.make_window(index=1)
        self.assertEqual(window.images[window.index], b)

        b.unlink()
        MainWindow.refresh_files(window)

        self.assertEqual(window.images, [self.source / "a.jpg", c])
        self.assertEqual(window.images[window.index], c)

    def test_rescan_clamps_to_the_last_image_at_the_end(self):
        a = self.add_image("a.jpg")
        b = self.add_image("b.jpg")
        window = self.make_window(index=1)
        self.assertEqual(window.images[window.index], b)

        b.unlink()
        MainWindow.refresh_files(window)

        self.assertEqual(window.images, [a])
        self.assertEqual(window.index, 0)

    def test_rescan_refreshes_destination_folders(self):
        self.add_image("a.jpg")
        first = self.dest / "First"
        first.mkdir()
        window = self.make_window()

        MainWindow.refresh_files(window)
        self.assertEqual(window._dest_folders, [first])

        second = self.dest / "Second"
        second.mkdir()
        MainWindow.refresh_files(window)

        self.assertEqual(window._dest_folders, [first, second])

    def test_rescan_shows_the_empty_state_when_the_source_is_empty(self):
        image = self.add_image("a.jpg")
        window = self.make_window()

        image.unlink()
        MainWindow.refresh_files(window)

        self.assertEqual(window.images, [])
        self.assertEqual(window.index, 0)
        self.assertFalse(self.sidebar_visible)
        self.assertEqual(self.visible_child, "empty")
        self.assertEqual(self.empty["title"], "No images in this folder")
        self.assertEqual(
            self.empty["icon"], "folder-pictures-symbolic"
        )

    def test_rescan_without_a_source_folder_shows_a_toast(self):
        window = self.make_window(images=[], index=0)
        window.folder = None

        MainWindow.refresh_files(window)

        self.assertEqual(self.toasts, ["Open a folder first."])
        self.assertEqual(self.shown, [])


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class FolderTreeContractTests(unittest.TestCase):
    class FakeChild:
        def __init__(self, value):
            self.value = value
            self.next = None

        def get_next_sibling(self):
            return self.next

    class FakeBox:
        def __init__(self):
            self.children = []

        def values(self):
            return [child.value for child in self.children]

        def get_first_child(self):
            return self.children[0] if self.children else None

        def remove(self, child):
            index = self.children.index(child)
            self.children.pop(index)
            if index > 0:
                self.children[index - 1].next = (
                    self.children[index]
                    if index < len(self.children)
                    else None
                )

        def append(self, value):
            child = FolderTreeContractTests.FakeChild(value)
            if self.children:
                self.children[-1].next = child
            self.children.append(child)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dest = self.root / "dest"
        self.source = self.dest / "Unsorted"
        self.dest.mkdir()
        self.source.mkdir()
        self.search_text = ""
        self.tree_calls = []
        self.stack_calls = []
        self.counts = []
        self.empty_texts = []

    def make_window(self, *, search=""):
        self.search_text = search
        window = MainWindow.__new__(MainWindow)
        window.dest_root = self.dest
        window.folder = self.source
        window._dest_folders = []
        window._dest_folders_deep = []
        window._dest_error = None
        window.folder_search = SimpleNamespace(
            get_text=lambda: self.search_text
        )
        window.folders_count = SimpleNamespace(
            set_text=self.counts.append
        )
        window.folder_stack = SimpleNamespace(
            set_visible_child_name=self.stack_calls.append
        )
        window.folder_empty = SimpleNamespace(
            set_text=self.empty_texts.append
        )
        window.folder_box = self.FakeBox()
        window.dest_tree = SimpleNamespace(
            set_root=lambda root, excluded: self.tree_calls.append(
                (root, excluded)
            )
        )
        window._restart_suggestions_if_viewing = lambda: None
        window._make_folder_button = lambda folder: (
            "folder",
            folder,
            MainWindow._suggestion_parent_label(window, folder),
        )
        window._make_create_button = lambda name: ("create", name)
        return window

    def test_empty_query_shows_the_destination_tree(self):
        window = self.make_window()
        art = self.dest / "Art"
        art.mkdir()

        MainWindow._refresh_dest_folders(window)

        self.assertEqual(window._dest_folders, [art])
        self.assertEqual(self.tree_calls[-1], (self.dest, self.source))
        self.assertEqual(self.stack_calls[-1], "tree")
        self.assertEqual(self.counts[-1], "1")
        self.assertEqual(window.folder_box.values(), [])

    def test_search_query_renders_only_matching_folders(self):
        art = self.dest / "Art"
        other = self.dest / "Other"
        art.mkdir()
        other.mkdir()
        window = self.make_window(search="art")
        window._dest_folders = [art, other]
        window._dest_folders_deep = [art, other]

        MainWindow._render_search_results(window)

        self.assertEqual(
            window.folder_box.values(), [("folder", art, None)]
        )
        self.assertEqual(self.stack_calls[-1], "list")
        self.assertEqual(self.counts[-1], "1 / 2")

    def test_search_matches_nested_folders_with_a_parent_label(self):
        nested = self.dest / "gachiakuta" / "Series" / "Tamsy"
        nested.mkdir(parents=True)
        window = self.make_window(search="tamsy")
        window._dest_folders_deep = [nested]

        MainWindow._render_search_results(window)

        self.assertEqual(
            window.folder_box.values(),
            [
                ("create", "tamsy"),
                ("folder", nested, "gachiakuta/Series"),
            ],
        )
        self.assertEqual(self.stack_calls[-1], "list")
        self.assertEqual(self.counts[-1], "1 / 1")

    def test_refresh_collects_nested_folders_for_search(self):
        parent = self.dest / "gachiakuta"
        nested = parent / "Tamsy"
        nested.mkdir(parents=True)
        window = self.make_window(search="tamsy")

        MainWindow._refresh_dest_folders(window)

        self.assertEqual(window._dest_folders, [parent])
        self.assertEqual(window._dest_folders_deep, [parent, nested])
        self.assertEqual(
            window.folder_box.values(),
            [
                ("create", "tamsy"),
                ("folder", nested, "gachiakuta"),
            ],
        )
        self.assertEqual(self.counts[-1], "1 / 2")

    def test_create_row_is_offered_when_only_a_nested_name_collides(self):
        nested = self.dest / "gachiakuta" / "Tamsy"
        nested.mkdir(parents=True)
        window = self.make_window(search="Tamsy")
        window._dest_folders_deep = [nested]

        MainWindow._render_search_results(window)

        self.assertEqual(
            window.folder_box.values(),
            [
                ("create", "Tamsy"),
                ("folder", nested, "gachiakuta"),
            ],
        )

    def test_refresh_with_a_query_uses_the_search_page(self):
        art = self.dest / "Art"
        art.mkdir()
        window = self.make_window(search="art")

        MainWindow._refresh_dest_folders(window)

        self.assertEqual(self.tree_calls[-1], (self.dest, self.source))
        self.assertEqual(
            window.folder_box.values(), [("folder", art, None)]
        )
        self.assertEqual(window._dest_folders_deep, [art])
        self.assertEqual(self.stack_calls[-1], "list")
        self.assertEqual(self.counts[-1], "1 / 1")

    def test_search_without_matches_offers_to_create_the_folder(self):
        window = self.make_window(search="New folder")
        window._dest_folders = []
        window._dest_folders_deep = []

        MainWindow._render_search_results(window)

        self.assertEqual(
            window.folder_box.values(), [("create", "New folder")]
        )
        self.assertEqual(self.stack_calls[-1], "list")
        self.assertEqual(self.counts[-1], "0")

    def test_invalid_search_without_matches_shows_the_empty_page(self):
        window = self.make_window(search=".hidden")
        window._dest_folders = [self.dest / "Art"]
        window._dest_folders_deep = [self.dest / "Art"]

        MainWindow._render_search_results(window)

        self.assertEqual(window.folder_box.values(), [])
        self.assertEqual(self.stack_calls[-1], "empty")
        self.assertIn("No folders match", self.empty_texts[-1])

    def test_clearing_the_query_returns_to_the_tree(self):
        art = self.dest / "Art"
        art.mkdir()
        window = self.make_window(search="art")
        window._dest_folders = [art]
        window._dest_folders_deep = [art]
        MainWindow._render_search_results(window)
        self.assertEqual(self.counts[-1], "1 / 1")

        self.search_text = ""
        MainWindow._on_folder_search_changed(window, None)

        self.assertEqual(self.stack_calls[-1], "tree")
        self.assertEqual(self.counts[-1], "1")

    def test_rerendering_replaces_previous_search_rows(self):
        art = self.dest / "Art"
        other = self.dest / "Other"
        art.mkdir()
        other.mkdir()
        window = self.make_window(search="art")
        window._dest_folders = [art, other]
        window._dest_folders_deep = [art, other]

        MainWindow._render_search_results(window)
        self.assertEqual(
            window.folder_box.values(), [("folder", art, None)]
        )

        self.search_text = "other"
        MainWindow._render_search_results(window)

        self.assertEqual(
            window.folder_box.values(), [("folder", other, None)]
        )

    def test_search_with_a_destination_error_shows_the_error_page(self):
        window = self.make_window(search="art")
        window._dest_folders = [self.dest / "Art"]
        window._dest_folders_deep = [self.dest / "Art"]
        window._dest_error = "Can't read the destination."

        MainWindow._render_search_results(window)

        self.assertEqual(window.folder_box.values(), [])
        self.assertEqual(self.stack_calls[-1], "empty")
        self.assertEqual(
            self.empty_texts[-1], "Can't read the destination."
        )
        self.assertEqual(self.counts[-1], "0")

    def test_create_and_move_resets_the_count_after_clearing_the_search(self):
        image = self.source / "pic.jpg"
        image.write_bytes(b"image")
        window = self.make_window(search="New")
        window.images = [image]
        moved = []
        window._move_to = moved.append

        def set_text(value):
            self.search_text = value
            if not value:
                MainWindow._on_folder_search_changed(window, None)

        window.folder_search = SimpleNamespace(
            get_text=lambda: self.search_text,
            set_text=set_text,
        )

        MainWindow._create_and_move(window, "New")

        created = self.dest / "New"
        self.assertEqual(moved, [created])
        self.assertEqual(self.counts[-1], "1")
        self.assertEqual(self.stack_calls[-1], "tree")

    def test_refresh_without_a_query_does_not_render_search_rows(self):
        art = self.dest / "Art"
        art.mkdir()
        window = self.make_window()

        MainWindow._refresh_dest_folders(window)

        self.assertEqual(window.folder_box.values(), [])
        self.assertEqual(self.stack_calls[-1], "tree")

    def test_refresh_without_a_query_and_no_folders_shows_the_message(self):
        window = self.make_window()

        MainWindow._refresh_dest_folders(window)

        self.assertEqual(window._dest_folders, [])
        self.assertEqual(self.counts[-1], "0")
        self.assertEqual(self.stack_calls[-1], "empty")
        self.assertIn(
            f"No folders to sort into inside {self.dest}",
            self.empty_texts[-1],
        )

    def test_refresh_without_a_destination_shows_the_placeholder(self):
        window = self.make_window()
        window.dest_root = None

        MainWindow._refresh_dest_folders(window)

        self.assertEqual(self.tree_calls[-1], (None, self.source))
        self.assertEqual(self.stack_calls[-1], "empty")
        self.assertIn(
            "Open a folder to choose destinations.", self.empty_texts
        )

    def test_apply_dest_root_updates_the_tree(self):
        window = MainWindow.__new__(MainWindow)
        window.dest_root = None
        window.folder = self.source
        window._dest_root_auto = True
        window._settings = Settings()
        window._save_preferences = lambda: None
        window.folder_search = SimpleNamespace(get_text=lambda: "")
        shown_paths = []
        window.dest_breadcrumb = SimpleNamespace(
            set_path=shown_paths.append,
        )
        window._cancel_suggestions = lambda: None
        window._refresh_dest_folders = lambda: None
        window.dest_tree = SimpleNamespace(
            set_root=lambda root, excluded: self.tree_calls.append(
                (root, excluded)
            )
        )

        self.assertTrue(
            MainWindow._apply_dest_root(
                window, self.dest, from_user=True
            )
        )

        self.assertEqual(
            self.tree_calls[-1], (self.dest.resolve(), self.source)
        )
        self.assertEqual(shown_paths, [self.dest.resolve()])

    def test_dest_tree_double_click_reuses_the_crumb_handler(self):
        window = MainWindow.__new__(MainWindow)
        window._on_dest_crumb_activated = mock.Mock(return_value=True)

        MainWindow._on_dest_tree_double_activated(window, self.dest)

        window._on_dest_crumb_activated.assert_called_once_with(self.dest)

    def test_sidebar_builds_the_tree_page_and_explains_the_clicks(self):
        source = inspect.getsource(MainWindow._build_sidebar)

        self.assertIn("DestTreePanel", source)
        self.assertIn('add_named(self.dest_tree, "tree")', source)
        self.assertIn(
            "Click a folder to move the current image there;", source
        )
        self.assertIn("double-click to sort inside it.", source)
        self.assertIn(
            "on_folder_double_activated=self._on_dest_tree_double_activated",
            source,
        )
        self.assertIn("double-click", source)


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class DestinationBreadcrumbTests(unittest.TestCase):
    class FakeEntry:
        def __init__(self, text=""):
            self.text = text
            self.classes = set()

        def get_text(self):
            return self.text

        def add_css_class(self, name):
            self.classes.add(name)

        def remove_css_class(self, name):
            self.classes.discard(name)

    class FakeSearchEntry:
        pass

    class FakeText:
        pass

    def make_window(self, text=""):
        window = MainWindow.__new__(MainWindow)
        window.dest_entry = self.FakeEntry(text)
        window.toasts = []
        window._toast = window.toasts.append
        return window

    def press_ctrl_l(self, window, focus=None):
        window.get_focus = lambda: focus
        fake_gtk = SimpleNamespace(
            Entry=self.FakeEntry,
            SearchEntry=self.FakeSearchEntry,
            Text=self.FakeText,
        )
        with mock.patch.object(window_module, "Gtk", fake_gtk):
            return MainWindow._on_key_pressed(
                window,
                None,
                Gdk.KEY_l,
                0,
                Gdk.ModifierType.CONTROL_MASK,
            )

    def test_crumb_activation_marks_destination_as_user_chosen(self):
        window = MainWindow.__new__(MainWindow)
        calls = []
        window._apply_dest_root = (
            lambda path, from_user: calls.append(
                (path, from_user)
            )
            or True
        )
        path = Path("/tmp/collection")

        accepted = MainWindow._on_dest_crumb_activated(window, path)

        self.assertTrue(accepted)
        self.assertEqual(calls, [(path, True)])

    def test_failed_crumb_activation_clears_the_hidden_error(self):
        window = MainWindow.__new__(MainWindow)
        window._apply_dest_root = (
            lambda _path, from_user: False
        )
        cleared = []
        window.dest_breadcrumb = SimpleNamespace(
            clear_error=lambda: cleared.append(True)
        )

        accepted = MainWindow._on_dest_crumb_activated(
            window, Path("/gone")
        )

        self.assertFalse(accepted)
        self.assertEqual(cleared, [True])

    def test_sidebar_wires_crumbs_to_the_user_destination_callback(self):
        source = inspect.getsource(MainWindow._build_sidebar)

        self.assertIn(
            "on_crumb_activated=self._on_dest_crumb_activated",
            source,
        )

    def test_empty_destination_entry_stays_in_edit_mode(self):
        window = self.make_window("   ")

        self.assertFalse(MainWindow._apply_dest_from_entry(window))

        self.assertIn("error", window.dest_entry.classes)
        self.assertEqual(
            window.toasts, ["Type a folder path first."]
        )

    def test_invalid_destination_entry_stays_in_edit_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            window = self.make_window(str(missing))

            self.assertFalse(
                MainWindow._apply_dest_from_entry(window)
            )

        self.assertIn("error", window.dest_entry.classes)
        self.assertEqual(len(window.toasts), 1)
        self.assertIn("Not a folder", window.toasts[0])

    def test_valid_destination_entry_applies_as_user_chosen(self):
        window = self.make_window("/tmp/collection")
        calls = []
        window._apply_dest_root = (
            lambda path, from_user: calls.append(
                (path, from_user)
            )
            or True
        )

        self.assertTrue(MainWindow._apply_dest_from_entry(window))

        self.assertEqual(
            calls, [(Path("/tmp/collection"), True)]
        )

    def test_destination_entry_activate_returns_the_apply_result(self):
        window = self.make_window()
        for result in (True, False):
            with self.subTest(result=result):
                window._apply_dest_from_entry = (
                    lambda value=result: value
                )
                self.assertEqual(
                    MainWindow._on_dest_entry_activate(window),
                    result,
                )

    def test_ctrl_l_starts_destination_path_edit(self):
        window = MainWindow.__new__(MainWindow)
        edits = []
        window.dest_breadcrumb = SimpleNamespace(
            entry=self.FakeEntry(),
            begin_edit=lambda: edits.append(True),
        )
        window.sidebar = SimpleNamespace(
            get_visible=lambda: True
        )

        accepted = self.press_ctrl_l(window)

        self.assertTrue(accepted)
        self.assertEqual(edits, [True])

    def test_ctrl_l_refocuses_an_active_destination_edit(self):
        window = MainWindow.__new__(MainWindow)
        entry = self.FakeEntry("typed")
        edits = []
        window.dest_breadcrumb = SimpleNamespace(
            entry=entry,
            begin_edit=lambda: edits.append(True),
        )
        window.sidebar = SimpleNamespace(
            get_visible=lambda: True
        )

        accepted = self.press_ctrl_l(window, focus=entry)

        self.assertTrue(accepted)
        self.assertEqual(edits, [True])

    def test_ctrl_l_ignores_focus_in_another_text_widget(self):
        window = MainWindow.__new__(MainWindow)
        edits = []
        window.dest_breadcrumb = SimpleNamespace(
            entry=self.FakeEntry(),
            begin_edit=lambda: edits.append(True),
        )
        window.sidebar = SimpleNamespace(
            get_visible=lambda: True
        )

        accepted = self.press_ctrl_l(
            window, focus=self.FakeEntry("search")
        )

        self.assertFalse(accepted)
        self.assertEqual(edits, [])

    def test_ctrl_l_is_ignored_while_the_sidebar_is_hidden(self):
        window = MainWindow.__new__(MainWindow)
        edits = []
        window.dest_breadcrumb = SimpleNamespace(
            entry=self.FakeEntry(),
            begin_edit=lambda: edits.append(True),
        )
        window.sidebar = SimpleNamespace(
            get_visible=lambda: False
        )

        accepted = self.press_ctrl_l(window)

        self.assertFalse(accepted)
        self.assertEqual(edits, [])


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class LoadFolderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.image = self.source / "a.jpg"
        self.image.write_bytes(b"image")
        self.synced = []
        self.visible_child = "viewer"

    def make_window(self):
        window = MainWindow.__new__(MainWindow)
        window.folder = None
        window.images = []
        window.index = 0
        window.sorted_count = 0
        window.dest_root = None
        window._dest_root_auto = True
        window._dest_error = None
        window._closed = False
        window._settings = Settings()
        window._save_preferences = lambda: None
        window._cancel_suggestions = lambda: None
        window._refresh_clip_dialog = lambda: None
        window._show_current = lambda: None
        window.set_title = lambda _title: None
        window.folder_search = SimpleNamespace(get_text=lambda: "")
        window.dest_breadcrumb = SimpleNamespace(
            set_path=lambda _path: None,
        )
        window.folders_count = SimpleNamespace(
            set_text=lambda _text: None
        )
        window.folder_stack = SimpleNamespace(
            set_visible_child_name=lambda _name: None
        )
        window.folder_empty = SimpleNamespace(set_text=lambda _text: None)
        window._restart_suggestions_if_viewing = lambda: None
        window.sidebar = SimpleNamespace(set_visible=lambda _value: None)
        window.stack = SimpleNamespace(
            set_visible_child_name=self.set_visible_child
        )
        window.title_widget = SimpleNamespace(
            set_title=lambda _value: None,
            set_subtitle=lambda _value: None,
        )
        window.empty_page = SimpleNamespace(
            set_icon_name=lambda _value: None,
            set_title=lambda _value: None,
            set_description=lambda _value: None,
        )
        window.source_tree = SimpleNamespace(
            set_current_folder=self.synced.append
        )
        self.tree_calls = []
        window.dest_tree = SimpleNamespace(
            set_root=lambda root, excluded: self.tree_calls.append(
                (root, excluded)
            )
        )
        return window

    def set_visible_child(self, name):
        self.visible_child = name

    def test_empty_folder_shows_the_empty_page(self):
        window = self.make_window()

        with mock.patch.object(window_module, "find_images", return_value=[]):
            MainWindow.load_folder(window, self.source)

        self.assertEqual(self.visible_child, "empty")

    def test_unreadable_folder_shows_the_empty_page(self):
        window = self.make_window()

        with mock.patch.object(
            window_module, "find_images", side_effect=OSError("denied")
        ):
            MainWindow.load_folder(window, self.source)

        self.assertEqual(self.visible_child, "empty")
        self.assertEqual(self.synced, [None])

    def test_successful_load_syncs_the_source_tree(self):
        window = self.make_window()

        with mock.patch.object(
            window_module, "find_images", return_value=[self.image]
        ):
            MainWindow.load_folder(window, self.source)

        self.assertEqual(self.synced, [self.source.resolve()])
        self.assertEqual(window.images, [self.image])

    def test_successful_load_updates_the_destination_tree_exclusion(self):
        window = self.make_window()

        with mock.patch.object(
            window_module, "find_images", return_value=[self.image]
        ):
            MainWindow.load_folder(window, self.source)

        self.assertEqual(
            self.tree_calls[-1],
            (self.source.parent.resolve(), self.source.resolve()),
        )

    def test_manual_destination_updates_the_exclusion_for_each_source(self):
        dest = self.root / "dest"
        dest.mkdir()
        other = self.root / "other"
        other.mkdir()
        other_image = other / "b.jpg"
        other_image.write_bytes(b"image")
        window = self.make_window()
        window.dest_root = dest.resolve()
        window._dest_root_auto = False

        with mock.patch.object(
            window_module, "find_images", return_value=[self.image]
        ):
            MainWindow.load_folder(window, self.source)

        self.assertEqual(
            self.tree_calls[-1],
            (dest.resolve(), self.source.resolve()),
        )

        with mock.patch.object(
            window_module, "find_images", return_value=[other_image]
        ):
            MainWindow.load_folder(window, other)

        self.assertEqual(
            self.tree_calls[-1],
            (dest.resolve(), other.resolve()),
        )

    def test_successful_load_persists_the_source_folder(self):
        window = self.make_window()
        window._settings = Settings()

        with mock.patch.object(
            window, "_save_preferences"
        ) as save:
            with mock.patch.object(
                window_module, "find_images", return_value=[self.image]
            ):
                MainWindow.load_folder(window, self.source)

        self.assertEqual(
            window._settings.last_source_folder, str(self.source.resolve())
        )
        save.assert_called_once_with()

    def test_failed_load_does_not_overwrite_the_saved_source_folder(self):
        window = self.make_window()
        window._settings = Settings(
            last_source_folder="/previous/source"
        )

        with mock.patch.object(
            window, "_save_preferences"
        ) as save:
            with mock.patch.object(
                window_module,
                "find_images",
                side_effect=OSError("denied"),
            ):
                MainWindow.load_folder(window, self.source)

        self.assertEqual(
            window._settings.last_source_folder, "/previous/source"
        )
        save.assert_not_called()

    def test_opening_the_current_folder_keeps_the_position(self):
        window = self.make_window()
        window.folder = self.source
        window.images = [self.image]
        window.index = 0
        loads = []
        reveals = []
        window.load_folder = loads.append
        window.source_tree = SimpleNamespace(reveal=reveals.append)

        MainWindow._open_source_folder(window, self.source)

        self.assertEqual(loads, [])
        self.assertEqual(reveals, [self.source])

    def test_opening_another_folder_loads_it(self):
        other = self.root / "other"
        other.mkdir()
        window = self.make_window()
        window.folder = other
        window.images = [self.image]
        loads = []
        window.load_folder = loads.append

        MainWindow._open_source_folder(window, self.source)

        self.assertEqual(loads, [self.source])


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class LastFolderMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.dest = self.root / "dest"
        self.source.mkdir()
        self.dest.mkdir()

    def make_restore_window(self, settings):
        window = MainWindow.__new__(MainWindow)
        window.folder = None
        window._settings = settings
        self.loads = []
        self.applied = []

        def load_folder(path):
            self.loads.append(path)
            window.folder = path

        window.load_folder = load_folder
        window._apply_dest_root = (
            lambda path, from_user: self.applied.append(
                (path, from_user)
            )
            or True
        )
        return window

    def make_apply_window(self):
        window = MainWindow.__new__(MainWindow)
        window.folder = self.source
        window.dest_root = None
        window._dest_root_auto = True
        window._settings = Settings()
        window._save_preferences = lambda: None
        window.folder_search = SimpleNamespace(get_text=lambda: "")
        window.dest_breadcrumb = SimpleNamespace(
            set_path=lambda _path: None
        )
        window.dest_tree = SimpleNamespace(
            set_root=lambda _root, excluded: None
        )
        window.dest_entry = SimpleNamespace(
            add_css_class=lambda _name: None
        )
        window._toast = lambda _message: None
        window._cancel_suggestions = lambda: None
        window._refresh_dest_folders = lambda: None
        return window

    def make_load_window(self, settings):
        window = MainWindow.__new__(MainWindow)
        window.folder = None
        window.images = []
        window.index = 0
        window.sorted_count = 0
        window.dest_root = None
        window._dest_root_auto = True
        window._dest_error = None
        window._closed = False
        window._settings = settings
        window._save_preferences = lambda: None
        window._cancel_suggestions = lambda: None
        window._refresh_clip_dialog = lambda: None
        window._show_current = lambda: None
        window.set_title = lambda _title: None
        window.folder_search = SimpleNamespace(get_text=lambda: "")
        window.dest_breadcrumb = SimpleNamespace(
            set_path=lambda _path: None
        )
        window.folders_count = SimpleNamespace(
            set_text=lambda _text: None
        )
        window.folder_stack = SimpleNamespace(
            set_visible_child_name=lambda _name: None
        )
        window.folder_empty = SimpleNamespace(set_text=lambda _text: None)
        window._restart_suggestions_if_viewing = lambda: None
        window.sidebar = SimpleNamespace(
            set_visible=lambda _value: None
        )
        window.stack = SimpleNamespace(
            set_visible_child_name=lambda _name: None
        )
        window.title_widget = SimpleNamespace(
            set_title=lambda _value: None,
            set_subtitle=lambda _value: None,
        )
        window.empty_page = SimpleNamespace(
            set_icon_name=lambda _value: None,
            set_title=lambda _value: None,
            set_description=lambda _value: None,
        )
        window.source_tree = SimpleNamespace(
            set_current_folder=lambda _folder: None
        )
        window.dest_tree = SimpleNamespace(
            set_root=lambda _root, excluded: None
        )
        return window

    def test_startup_restores_the_saved_source_folder(self):
        window = self.make_restore_window(
            Settings(last_source_folder=str(self.source))
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [self.source])
        self.assertEqual(self.applied, [])

    def test_missing_saved_source_folder_is_silently_skipped(self):
        window = self.make_restore_window(
            Settings(last_source_folder=str(self.root / "missing"))
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [])
        self.assertEqual(self.applied, [])

    def test_expanduser_failure_in_saved_source_is_silently_skipped(self):
        window = self.make_restore_window(
            Settings(last_source_folder="~nosuchuser/photos")
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [])
        self.assertEqual(self.applied, [])

    def test_saved_source_that_is_a_file_is_silently_skipped(self):
        source_file = self.root / "not-a-folder"
        source_file.write_text("not a folder", encoding="utf-8")
        window = self.make_restore_window(
            Settings(last_source_folder=str(source_file))
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [])
        self.assertEqual(self.applied, [])

    def test_saved_destination_is_applied_as_user_chosen(self):
        window = self.make_restore_window(
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder=str(self.dest),
            )
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [self.source])
        self.assertEqual(self.applied, [(self.dest, True)])

    def test_missing_saved_destination_is_silently_ignored(self):
        window = self.make_restore_window(
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder=str(self.root / "missing"),
            )
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [self.source])
        self.assertEqual(self.applied, [])

    def test_expanduser_failure_in_saved_destination_is_silently_ignored(
        self,
    ):
        window = self.make_restore_window(
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder="~nosuchuser/photos",
            )
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [self.source])
        self.assertEqual(self.applied, [])

    def test_saved_destination_that_is_a_file_is_silently_ignored(self):
        dest_file = self.root / "not-a-folder"
        dest_file.write_text("not a folder", encoding="utf-8")
        window = self.make_restore_window(
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder=str(dest_file),
            )
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(self.loads, [self.source])
        self.assertEqual(self.applied, [])

    def test_failed_restored_source_skips_the_destination_and_keeps_settings(
        self,
    ):
        window = self.make_load_window(
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder=str(self.dest),
            )
        )

        with mock.patch.object(
            window, "_save_preferences"
        ) as save:
            with mock.patch.object(
                window_module,
                "find_images",
                side_effect=OSError("denied"),
            ):
                MainWindow._restore_last_folders(window, None)

        self.assertIsNone(window.folder)
        self.assertIsNone(window.dest_root)
        self.assertEqual(
            window._settings,
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder=str(self.dest),
            ),
        )
        save.assert_not_called()

    def test_cli_source_still_applies_the_saved_destination(self):
        other = self.root / "other"
        other.mkdir()
        window = self.make_load_window(
            Settings(
                last_source_folder=str(other),
                last_dest_folder=str(self.dest),
            )
        )

        MainWindow._restore_last_folders(window, self.source)

        self.assertEqual(window.folder, self.source.resolve())
        self.assertEqual(window.dest_root, self.dest.resolve())
        self.assertFalse(window._dest_root_auto)
        self.assertEqual(
            window._settings.last_source_folder, str(self.source.resolve())
        )
        self.assertEqual(
            window._settings.last_dest_folder, str(self.dest.resolve())
        )

    def test_restored_source_keeps_the_saved_destination(self):
        window = self.make_load_window(
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder=str(self.dest),
            )
        )

        MainWindow._restore_last_folders(window, None)

        self.assertEqual(window.folder, self.source.resolve())
        self.assertEqual(window.dest_root, self.dest.resolve())
        self.assertFalse(window._dest_root_auto)
        self.assertEqual(
            window._settings.last_source_folder, str(self.source.resolve())
        )
        self.assertEqual(
            window._settings.last_dest_folder, str(self.dest.resolve())
        )

    def test_restored_source_without_a_saved_destination_uses_its_parent(
        self,
    ):
        window = self.make_load_window(
            Settings(last_source_folder=str(self.source))
        )

        with mock.patch.object(
            window, "_save_preferences"
        ) as save:
            MainWindow._restore_last_folders(window, None)

        self.assertEqual(window.folder, self.source.resolve())
        self.assertEqual(window.dest_root, self.source.parent.resolve())
        self.assertTrue(window._dest_root_auto)
        self.assertEqual(
            window._settings.last_source_folder, str(self.source.resolve())
        )
        self.assertIsNone(window._settings.last_dest_folder)
        save.assert_called_once_with()

    def test_cli_initial_folder_wins_over_the_saved_source(self):
        other = self.root / "other"
        other.mkdir()
        window = self.make_restore_window(
            Settings(last_source_folder=str(other))
        )

        MainWindow._restore_last_folders(window, self.source)

        self.assertEqual(self.loads, [self.source])
        self.assertEqual(self.applied, [])

    def test_user_destination_is_persisted(self):
        window = self.make_apply_window()

        with mock.patch.object(
            window, "_save_preferences"
        ) as save:
            self.assertTrue(
                MainWindow._apply_dest_root(
                    window, self.dest, from_user=True
                )
            )

        self.assertFalse(window._dest_root_auto)
        self.assertEqual(
            window._settings.last_dest_folder, str(self.dest.resolve())
        )
        save.assert_called_once_with()

    def test_automatic_destination_is_not_persisted(self):
        window = self.make_apply_window()

        with mock.patch.object(
            window, "_save_preferences"
        ) as save:
            self.assertTrue(
                MainWindow._apply_dest_root(
                    window, self.dest, from_user=False
                )
            )

        self.assertIsNone(window._settings.last_dest_folder)
        save.assert_not_called()

    def test_automatic_destination_clears_the_saved_destination(self):
        window = self.make_load_window(
            Settings(
                last_source_folder="/previous/source",
                last_dest_folder=str(self.dest),
            )
        )

        with mock.patch.object(window, "_save_preferences") as save:
            MainWindow.load_folder(window, self.source)

        self.assertEqual(window.dest_root, self.source.parent.resolve())
        self.assertTrue(window._dest_root_auto)
        self.assertIsNone(window._settings.last_dest_folder)
        self.assertEqual(
            window._settings.last_source_folder, str(self.source.resolve())
        )
        save.assert_called_once_with()

    def test_explicit_destination_keeps_the_saved_destination(self):
        window = self.make_load_window(
            Settings(
                last_source_folder="/previous/source",
                last_dest_folder=str(self.dest.resolve()),
            )
        )
        window.dest_root = self.dest.resolve()
        window._dest_root_auto = False

        with mock.patch.object(window, "_save_preferences") as save:
            MainWindow.load_folder(window, self.source)

        self.assertEqual(window.dest_root, self.dest.resolve())
        self.assertFalse(window._dest_root_auto)
        self.assertEqual(
            window._settings.last_dest_folder, str(self.dest.resolve())
        )
        self.assertEqual(
            window._settings.last_source_folder, str(self.source.resolve())
        )
        save.assert_called_once_with()

    def test_rejected_user_destination_leaves_settings_untouched(self):
        window = self.make_apply_window()
        window._settings = Settings(
            last_source_folder=str(self.source),
            last_dest_folder=str(self.dest),
        )

        with mock.patch.object(
            window, "_save_preferences"
        ) as save:
            self.assertFalse(
                MainWindow._apply_dest_root(
                    window, self.root / "not-a-folder", from_user=True
                )
            )

        self.assertEqual(
            window._settings,
            Settings(
                last_source_folder=str(self.source),
                last_dest_folder=str(self.dest),
            ),
        )
        save.assert_not_called()


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class ClipDialogTests(unittest.TestCase):
    class FakeRow:
        def __init__(self):
            self.subtitle = None
            self.sensitive = None
            self.visible = None

        def set_subtitle(self, value):
            self.subtitle = value

        def set_sensitive(self, value):
            self.sensitive = value

        def set_visible(self, value):
            self.visible = value

    class FakeProgressRow:
        def __init__(self):
            self.subtitle = None
            self.visible = None

        def set_subtitle(self, value):
            self.subtitle = value

        def set_visible(self, value):
            self.visible = value

    class FakeLabel:
        def __init__(self):
            self.text = None

        def set_text(self, value):
            self.text = value

    class FakeProgressBar:
        def __init__(self):
            self.fraction = None

        def set_fraction(self, value):
            self.fraction = value

    class FakeSuggestions:
        def __init__(
            self,
            *,
            installed=True,
            stats=None,
            last_update=None,
            busy=False,
        ):
            self.installed = installed
            self.stats = stats
            self.last_update = last_update
            self.busy = busy
            self.cache_stats_calls = 0
            self.clear_calls = 0
            self.request_scan_calls = 0

        @property
        def model_installed(self):
            return self.installed

        @property
        def model_size_label(self):
            return "89.1 MB"

        @property
        def model_busy(self):
            return self.busy

        @property
        def is_maintaining(self):
            return False

        def cache_stats(self):
            self.cache_stats_calls += 1
            if self.stats is None:
                raise AssertionError("cache_stats must not run on GTK thread")
            return self.stats

        def clear_cache(self):
            self.clear_calls += 1

        def clear_request(self):
            pass

        def request_scan(self, *args, **kwargs):
            self.request_scan_calls += 1
            return True

    def make_window(self, suggestions, *, cache_stats=None):
        window = MainWindow.__new__(MainWindow)
        window._closed = False
        window._suggestions = suggestions
        window._cache_stats = cache_stats
        window._cache_stats_error = None
        window._cache_stats_request_id = 0
        window._clip_maintenance_running = False
        window._clip_destructive_running = False
        window._suggestion_min_sequence = 0
        window._clip_rescan_row = self.FakeRow()
        window._clip_model_status_row = self.FakeRow()
        window._clip_download_row = self.FakeRow()
        window._clip_progress_row = self.FakeProgressRow()
        window._clip_remove_row = self.FakeRow()
        window._clip_verify_row = self.FakeRow()
        window._clip_model_folder_row = self.FakeRow()
        window._clip_cache_status_row = self.FakeRow()
        window._clip_clear_row = self.FakeRow()
        window._clip_delete_rescan_row = self.FakeRow()
        window._clip_prune_row = self.FakeRow()
        window._clip_cache_folder_row = self.FakeRow()
        window._clip_filter_action_rows = [
            self.FakeRow(),
            self.FakeRow(),
        ]
        window._clip_folder_filters_row = self.FakeRow()
        window._clip_download_percent_label = self.FakeLabel()
        window._clip_download_speed_label = self.FakeLabel()
        window._clip_download_progress = self.FakeProgressBar()
        window._clip_cancel_download_button = SimpleNamespace(
            visible=None,
            set_visible=lambda value: setattr(
                window._clip_cancel_download_button, "visible", value
            ),
        )
        window.suggestion_status = SimpleNamespace(
            text=None,
            tooltip=None,
            set_text=lambda value: setattr(
                window.suggestion_status, "text", value
            ),
            set_tooltip_text=lambda value: setattr(
                window.suggestion_status, "tooltip", value
            ),
        )
        window.suggestion_spinner = SimpleNamespace(
            stopped=False,
            visible=None,
            stop=lambda: setattr(
                window.suggestion_spinner, "stopped", True
            ),
            set_visible=lambda value: setattr(
                window.suggestion_spinner, "visible", value
            ),
            start=lambda: setattr(
                window.suggestion_spinner, "stopped", False
            ),
        )
        window.suggestion_progress = SimpleNamespace(
            visible=None,
            fraction=None,
            set_visible=lambda value: setattr(
                window.suggestion_progress, "visible", value
            ),
            set_fraction=lambda value: setattr(
                window.suggestion_progress, "fraction", value
            ),
        )
        window.suggestion_cancel_button = SimpleNamespace(
            visible=None,
            set_visible=lambda value: setattr(
                window.suggestion_cancel_button, "visible", value
            ),
        )
        return window

    def refresh_dialog(self, window):
        MainWindow._refresh_clip_dialog(window)

    def test_dialog_is_560_wide_and_sized_from_measured_content(self):
        class FakeDialog:
            def __init__(self):
                self.width = None
                self.height = None

            def set_content_width(self, value):
                self.width = value

            def set_content_height(self, value):
                self.height = value

        class FakeToolbar:
            def __init__(self):
                self.calls = []

            def measure(self, orientation, width):
                self.calls.append((orientation, width))
                return (100, 885)

        dialog = FakeDialog()
        toolbar = FakeToolbar()

        MainWindow._apply_clip_dialog_geometry(dialog, toolbar)

        self.assertEqual(dialog.width, 560)
        self.assertEqual(dialog.height, 885)
        self.assertEqual(
            toolbar.calls,
            [(window_module.Gtk.Orientation.VERTICAL, 560)],
        )

    def test_dialog_groups_and_rows_are_in_the_expected_order(self):
        source = inspect.getsource(MainWindow._build_clip_dialog)
        groups = [
            source.index('Adw.PreferencesGroup(title="Suggestions")'),
            source.index('"Folder filters"'),
            source.index('Adw.PreferencesGroup(title="Model settings")'),
            source.index('Adw.PreferencesGroup(title="Cache settings")'),
        ]
        self.assertEqual(groups, sorted(groups))

        suggestions_block = source[groups[0]:groups[1]]
        filters_block = source[groups[1]:groups[2]]
        model_block = source[groups[2]:groups[3]]
        cache_block = source[groups[3]:]

        self.assertLess(
            suggestions_block.index('"Rescan files"'),
            suggestions_block.index('"Delete and rescan…"'),
        )
        self.assertLess(
            suggestions_block.index('"Delete and rescan…"'),
            suggestions_block.index('"Delete cache…"'),
        )
        for title in (
            '"Rescan files"',
            '"Delete and rescan…"',
            '"Delete cache…"',
        ):
            self.assertIn(title, suggestions_block)

        self.assertIn("Folder filters", filters_block)
        self.assertIn("_show_clip_folder_filters", filters_block)
        self.assertNotIn(
            'Adw.PreferencesGroup(title="Folder filters")', source
        )
        self.assertIn("Adw.NavigationView()", source)
        self.assertIn('main_page.set_tag("main")', source)

        filters_page = inspect.getsource(
            MainWindow._build_clip_folder_filters_page
        )
        self.assertIn(
            'Adw.PreferencesGroup(title="Folder filters")', filters_page
        )
        self.assertIn("_rebuild_clip_folder_filters()", filters_page)
        self.assertIn('set_tag("folder-filters")', filters_page)

        for title in (
            '"CLIP model"',
            '"Download CLIP model"',
            '"Remove CLIP model…"',
            '"Verify model files"',
            '"Model folder"',
        ):
            self.assertIn(title, model_block)

        for title in (
            '"Embedding cache"',
            '"Prune stale entries"',
            '"Embedding cache folder"',
        ):
            self.assertIn(title, cache_block)
        self.assertNotIn('"Clear embedding cache…"', source)

    def test_folder_filter_rows_explain_exclusions_and_inclusions(self):
        source = inspect.getsource(MainWindow._rebuild_clip_folder_filters)
        subpage = inspect.getsource(
            MainWindow._build_clip_folder_filters_page
        )

        for text in (
            '"No folders excluded"',
            '"Exclude folder…"',
            '"+ Except"',
        ):
            self.assertIn(text, source)
        self.assertIn(
            "CLIP skips these folders when scanning and suggesting.",
            subpage,
        )
        for text in (
            '"Excluded folders"',
            '"Included folders"',
            '"Add folder…"',
            "Re-enable a destination subfolder",
        ):
            self.assertNotIn(text, source)

    def test_dialog_maintenance_disables_folder_filter_rows(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions)

        self.refresh_dialog(window)
        self.assertTrue(
            all(
                row.sensitive is True
                for row in window._clip_filter_action_rows
            )
        )
        self.assertTrue(window._clip_folder_filters_row.sensitive)

        window._clip_maintenance_running = True
        self.refresh_dialog(window)

        self.assertTrue(
            all(
                row.sensitive is False
                for row in window._clip_filter_action_rows
            )
        )
        self.assertFalse(window._clip_folder_filters_row.sensitive)

        window._clip_maintenance_running = False
        self.refresh_dialog(window)

        self.assertTrue(
            all(
                row.sensitive is True
                for row in window._clip_filter_action_rows
            )
        )
        self.assertTrue(window._clip_folder_filters_row.sensitive)

    def test_opening_the_dialog_scrolls_to_the_top_before_presenting(self):
        window = MainWindow.__new__(MainWindow)
        calls = []
        window._refresh_clip_dialog = lambda: calls.append("refresh")
        window._request_cache_stats = lambda: calls.append("stats")
        window._clip_navigation = SimpleNamespace(
            pop_to_tag=lambda tag: calls.append(("pop", tag))
        )
        window._clip_page = SimpleNamespace(
            scroll_to_top=lambda: calls.append("scroll")
        )
        window._clip_dialog = SimpleNamespace(
            present=lambda parent: calls.append(("present", parent))
        )

        MainWindow._on_clip_clicked(window, None)

        self.assertEqual(calls[0], "refresh")
        self.assertEqual(
            calls[-3:],
            [("pop", "main"), "scroll", ("present", window)],
        )

    def test_folder_filters_page_is_pushed_only_once(self):
        window = MainWindow.__new__(MainWindow)
        page = object()
        pushes = []

        class FakeNavigation:
            def __init__(self):
                self.stack = []
                self.visible = None

            def get_navigation_stack(self):
                return tuple(self.stack)

            def get_visible_page(self):
                return self.visible

            def push(self, candidate):
                pushes.append(candidate)
                self.stack.append(candidate)
                self.visible = candidate

        navigation = FakeNavigation()
        window._clip_navigation = navigation
        window._clip_folder_filters_page = page
        rebuilds = []
        window._rebuild_clip_folder_filters = (
            lambda: rebuilds.append(True)
        )

        MainWindow._show_clip_folder_filters(window)
        MainWindow._show_clip_folder_filters(window)

        self.assertEqual(pushes, [page])
        self.assertIs(navigation.visible, page)
        self.assertEqual(rebuilds, [True, True])

    def test_folder_filters_page_does_not_push_when_already_stacked(self):
        window = MainWindow.__new__(MainWindow)
        page = object()
        dummy = object()
        pushes = []

        class FakeNavigation:
            def __init__(self):
                self.stack = [page, dummy]
                self.visible = dummy

            def get_navigation_stack(self):
                return tuple(self.stack)

            def get_visible_page(self):
                return self.visible

            def push(self, candidate):
                pushes.append(candidate)
                self.stack.append(candidate)
                self.visible = candidate

        window._clip_navigation = FakeNavigation()
        window._clip_folder_filters_page = page
        rebuilds = []
        window._rebuild_clip_folder_filters = (
            lambda: rebuilds.append(True)
        )

        MainWindow._show_clip_folder_filters(window)

        self.assertEqual(pushes, [])
        self.assertEqual(rebuilds, [True])

    def test_header_has_only_the_source_toggle_and_title(self):
        source = inspect.getsource(MainWindow._build_ui)

        self.assertIn('"sidebar-show-symbolic"', source)
        self.assertIn("Gtk.ToggleButton()", source)
        self.assertIn("Adw.OverlaySplitView()", source)
        self.assertIn('"show-sidebar"', source)
        self.assertIn("GObject.BindingFlags.BIDIRECTIONAL", source)
        self.assertIn("GObject.BindingFlags.SYNC_CREATE", source)
        self.assertIn("header.pack_start(self.source_toggle)", source)
        self.assertIn("header.set_title_widget(self.title_widget)", source)

        self.assertNotIn("pack_end", source)
        self.assertNotIn("Gio.Menu", source)
        self.assertNotIn("MenuButton", source)
        self.assertNotIn("open_button", source)
        self.assertNotIn("undo_button", source)
        self.assertNotIn("clip_button", source)

    def test_bottom_bar_has_gear_and_rescan_buttons(self):
        source = inspect.getsource(MainWindow._build_bottom_bar)

        self.assertIn('icon_name="emblem-system-symbolic"', source)
        self.assertIn('"CLIP settings"', source)
        self.assertIn('icon_name="system-search-symbolic"', source)
        self.assertIn('"Rescan files (Ctrl+R)"', source)
        self.assertIn("_on_clip_clicked", source)
        self.assertIn("_on_rescan_clicked", source)
        self.assertIn(
            "toolbar.add_bottom_bar(self._build_bottom_bar())",
            inspect.getsource(MainWindow._build_ui),
        )

    def test_undo_button_is_below_remove_photo_in_the_sidebar(self):
        source = inspect.getsource(MainWindow._build_sidebar)

        remove = source.index("self.sidebar.append(self.remove_button)")
        undo = source.index("self.sidebar.append(self.undo_button)")
        hint = source.index("self.sidebar.append(hint)")

        self.assertLess(remove, undo)
        self.assertLess(undo, hint)
        self.assertIn('"edit-undo-symbolic"', source)
        self.assertIn('"Undo"', source)

    def test_rescan_button_refreshes_files(self):
        calls = []
        window = MainWindow.__new__(MainWindow)
        window.refresh_files = lambda: calls.append("refresh")

        MainWindow._on_rescan_clicked(window, None)

        self.assertEqual(calls, ["refresh"])

    def test_dialog_uses_cached_stats_and_enables_bytes_only_cache(self):
        suggestions = self.FakeSuggestions(installed=True)
        stats = SimpleNamespace(entries=0, bytes=2048)
        window = self.make_window(suggestions, cache_stats=stats)

        self.refresh_dialog(window)

        self.assertEqual(suggestions.cache_stats_calls, 0)
        self.assertTrue(window._clip_clear_row.sensitive)
        self.assertTrue(window._clip_delete_rescan_row.sensitive)
        self.assertTrue(window._clip_prune_row.sensitive)
        self.assertIn("0 entries", window._clip_cache_status_row.subtitle)
        self.assertIn("2 KB", window._clip_cache_status_row.subtitle)
        self.assertIn("Installed", window._clip_model_status_row.subtitle)
        self.assertFalse(window._clip_download_row.sensitive)
        self.assertTrue(window._clip_remove_row.sensitive)
        self.assertTrue(window._clip_verify_row.sensitive)

    def test_dialog_disables_cache_actions_when_stats_are_unknown(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions, cache_stats=None)

        self.refresh_dialog(window)

        self.assertFalse(window._clip_clear_row.sensitive)
        self.assertFalse(window._clip_delete_rescan_row.sensitive)
        self.assertFalse(window._clip_prune_row.sensitive)
        self.assertEqual(
            window._clip_cache_status_row.subtitle, "Reading cache…"
        )

    def test_delete_and_rescan_remains_available_with_a_known_empty_cache(self):
        # The row still rescans when there is nothing to delete, so an empty
        # snapshot must not make it unreachable.
        suggestions = self.FakeSuggestions(installed=True)
        stats = SimpleNamespace(entries=0, bytes=0)
        window = self.make_window(suggestions, cache_stats=stats)

        self.refresh_dialog(window)

        self.assertFalse(window._clip_clear_row.sensitive)
        self.assertTrue(window._clip_delete_rescan_row.sensitive)
        self.assertFalse(window._clip_prune_row.sensitive)

    def test_delete_and_rescan_is_disabled_during_maintenance_and_stats_error(
        self,
    ):
        stats = SimpleNamespace(entries=0, bytes=0)
        window = self.make_window(
            self.FakeSuggestions(installed=True), cache_stats=stats
        )
        window._clip_maintenance_running = True
        self.refresh_dialog(window)
        self.assertFalse(window._clip_delete_rescan_row.sensitive)

        window = self.make_window(
            self.FakeSuggestions(installed=True), cache_stats=stats
        )
        window._cache_stats = None
        window._cache_stats_error = "couldn't read"
        self.refresh_dialog(window)
        self.assertFalse(window._clip_delete_rescan_row.sensitive)

        window = self.make_window(
            self.FakeSuggestions(installed=True, busy=True), cache_stats=stats
        )
        self.refresh_dialog(window)
        self.assertFalse(window._clip_delete_rescan_row.sensitive)

    def test_dialog_download_enabled_only_when_missing_and_idle(self):
        missing = self.FakeSuggestions(installed=False)
        window = self.make_window(missing)
        self.refresh_dialog(window)
        self.assertTrue(window._clip_download_row.sensitive)
        self.assertFalse(window._clip_remove_row.sensitive)
        self.assertFalse(window._clip_verify_row.sensitive)
        self.assertEqual(
            window._clip_model_status_row.subtitle, "Not installed"
        )

        busy = self.FakeSuggestions(installed=False, busy=True)
        window = self.make_window(busy)
        self.refresh_dialog(window)
        self.assertFalse(window._clip_download_row.sensitive)

    def test_dialog_maintenance_disables_all_actions(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(
            suggestions, cache_stats=SimpleNamespace(entries=1, bytes=10)
        )
        window._clip_maintenance_running = True

        self.refresh_dialog(window)

        for row in (
            window._clip_rescan_row,
            window._clip_download_row,
            window._clip_remove_row,
            window._clip_verify_row,
            window._clip_model_folder_row,
            window._clip_clear_row,
            window._clip_delete_rescan_row,
            window._clip_prune_row,
            window._clip_cache_folder_row,
        ):
            self.assertFalse(row.sensitive)

    def test_dialog_progress_shows_percent_speed_and_bytes(self):
        update = SuggestionUpdate(
            phase=PHASE_LOADING_MODEL,
            downloaded=45_200_000,
            download_total=89_117_001,
            download_speed=12_400_000.0,
        )
        suggestions = self.FakeSuggestions(last_update=update)
        window = self.make_window(suggestions)

        self.refresh_dialog(window)

        self.assertTrue(window._clip_progress_row.visible)
        self.assertFalse(window._clip_download_row.visible)
        self.assertTrue(window._clip_cancel_download_button.visible)
        self.assertEqual(window._clip_download_percent_label.text, "50%")
        self.assertEqual(window._clip_download_speed_label.text, "12.4 MB/s")
        self.assertAlmostEqual(
            window._clip_download_progress.fraction,
            update.download_fraction,
        )
        self.assertIn("45.2 MB of 89.1 MB", window._clip_progress_row.subtitle)

    def test_dialog_progress_handles_unknown_speed(self):
        update = SuggestionUpdate(
            phase=PHASE_LOADING_MODEL,
            downloaded=10,
            download_total=100,
            download_speed=None,
        )
        window = self.make_window(
            self.FakeSuggestions(last_update=update)
        )

        self.refresh_dialog(window)

        self.assertEqual(window._clip_download_percent_label.text, "10%")
        self.assertEqual(
            window._clip_download_speed_label.text, "Calculating speed…"
        )

    def test_dialog_progress_hidden_on_completion_and_cancel(self):
        for phase in (PHASE_READY, PHASE_MODEL_MISSING, PHASE_ERROR):
            with self.subTest(phase=phase):
                update = SuggestionUpdate(
                    phase=phase,
                    downloaded=100,
                    download_total=100,
                    complete=phase == PHASE_READY,
                )
                window = self.make_window(
                    self.FakeSuggestions(last_update=update)
                )
                self.refresh_dialog(window)
                self.assertFalse(window._clip_progress_row.visible)
                self.assertTrue(window._clip_download_row.visible)
                self.assertFalse(
                    window._clip_cancel_download_button.visible
                )

    def test_dialog_progress_hidden_while_loading_without_a_download(self):
        update = SuggestionUpdate(
            phase=PHASE_LOADING_MODEL,
            message="Loading CLIP model…",
        )
        window = self.make_window(
            self.FakeSuggestions(last_update=update)
        )

        self.refresh_dialog(window)

        self.assertFalse(window._clip_progress_row.visible)
        self.assertTrue(window._clip_download_row.visible)
        self.assertFalse(window._clip_cancel_download_button.visible)

    def test_sidebar_download_progress_uses_percent_and_speed(self):
        window = self.make_window(self.FakeSuggestions())
        window._render_suggestion_rows = lambda matches: None
        window._set_suggestion_action = lambda label, mode: None
        update = SuggestionUpdate(
            phase=PHASE_LOADING_MODEL,
            downloaded=45_200_000,
            download_total=89_117_001,
            download_speed=12_400_000.0,
        )

        MainWindow._render_suggestion_update(window, update, ())

        self.assertEqual(
            window.suggestion_status.text,
            "Downloading CLIP model… 50% · 12.4 MB/s",
        )
        self.assertEqual(
            window.suggestion_status.tooltip,
            "45.2 MB of 89.1 MB",
        )
        self.assertTrue(window.suggestion_progress.visible)
        self.assertIsNotNone(window.suggestion_progress.fraction)
        self.assertTrue(window.suggestion_cancel_button.visible)

    def test_sidebar_progress_hidden_after_download(self):
        window = self.make_window(self.FakeSuggestions())
        window._render_suggestion_rows = lambda matches: None
        window._set_suggestion_action = lambda label, mode: None
        update = SuggestionUpdate(
            phase=PHASE_MODEL_MISSING,
            message="Download cancelled. Manual sorting still works.",
        )

        MainWindow._render_suggestion_update(window, update, ())

        self.assertTrue(window.suggestion_spinner.stopped)
        self.assertFalse(window.suggestion_spinner.visible)
        self.assertFalse(window.suggestion_progress.visible)
        self.assertFalse(window.suggestion_cancel_button.visible)

    def test_maintenance_handlers_are_wired_in_the_dialog(self):
        source = inspect.getsource(MainWindow._build_clip_dialog)
        for handler in (
            "refresh_files",
            "_on_clear_cache_clicked",
            "_on_delete_cache_and_rescan_clicked",
            "_on_prune_cache_clicked",
            "_on_download_model_clicked",
            "_on_remove_model_clicked",
            "_on_verify_model_clicked",
            "_on_open_model_folder_clicked",
            "_on_open_cache_folder_clicked",
        ):
            self.assertIn(handler, source)

    def test_dialog_cancel_button_uses_existing_cancel_path(self):
        window = self.make_window(self.FakeSuggestions())
        calls = []
        window._cancel_suggestion_download = lambda: calls.append(True)

        MainWindow._on_clip_cancel_download_clicked(window, None)

        self.assertEqual(calls, [True])

    def test_cache_stat_failure_shows_an_explicit_error(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions, cache_stats=None)
        window._cache_stats_request_id = 1

        MainWindow._apply_cache_stats(window, 1, None)

        self.assertIsNone(window._cache_stats)
        self.assertIsNotNone(window._cache_stats_error)
        self.assertIn(
            "Couldn't read cache",
            window._clip_cache_status_row.subtitle,
        )
        self.assertFalse(window._clip_clear_row.sensitive)
        self.assertFalse(window._clip_delete_rescan_row.sensitive)
        self.assertFalse(window._clip_prune_row.sensitive)

    def test_cache_stat_invalidation_drops_stale_actions(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(
            suggestions, cache_stats=SimpleNamespace(entries=2, bytes=20)
        )
        window._cache_stats_request_id = 4

        MainWindow._invalidate_cache_stats(window)
        self.refresh_dialog(window)

        self.assertIsNone(window._cache_stats)
        self.assertFalse(window._clip_clear_row.sensitive)
        self.assertFalse(window._clip_delete_rescan_row.sensitive)
        self.assertFalse(window._clip_prune_row.sensitive)
        self.assertEqual(
            window._clip_cache_status_row.subtitle, "Reading cache…"
        )

    def test_rescan_is_guarded_during_all_maintenance(self):
        window = self.make_window(self.FakeSuggestions())
        window._clip_maintenance_running = True
        window._clip_destructive_running = False
        window.folder = Path("/tmp/source")
        window.images = [Path("/tmp/source/a.jpg")]
        window.index = 0
        toasts = []
        window._toast = lambda message, timeout=2: toasts.append(message)

        MainWindow.refresh_files(window)

        self.assertEqual(
            toasts, ["Wait for CLIP maintenance to finish."]
        )

    def test_toast_routes_to_the_open_clip_dialog(self):
        class FakeToast:
            def __init__(self, title=None):
                self.title = title
                self.timeout = None

            def set_timeout(self, timeout):
                self.timeout = timeout

        class FakeOverlay:
            def __init__(self):
                self.toasts = []
                self.dismissed = 0

            def dismiss_all(self):
                self.dismissed += 1

            def add_toast(self, toast):
                self.toasts.append(toast)

        window = MainWindow.__new__(MainWindow)
        window.toast_overlay = FakeOverlay()
        window._clip_toast_overlay = FakeOverlay()
        dialog = SimpleNamespace(
            get_visible=lambda: True, get_mapped=lambda: True
        )
        window._clip_dialog = dialog

        with mock.patch.object(window_module.Adw, "Toast", FakeToast):
            MainWindow._toast(window, "dialog toast", timeout=3)
            self.assertIs(MainWindow._alert_parent(window), dialog)

            dialog.get_mapped = lambda: False
            MainWindow._toast(window, "window toast", timeout=2)
            self.assertIs(MainWindow._alert_parent(window), window)

        self.assertEqual(
            [toast.title for toast in window._clip_toast_overlay.toasts],
            ["dialog toast"],
        )
        self.assertEqual(
            [toast.title for toast in window.toast_overlay.toasts],
            ["window toast"],
        )
        self.assertEqual(
            window._clip_toast_overlay.toasts[0].timeout, 3
        )

    def test_libadwaita_dialog_guard_has_a_useful_message(self):
        with mock.patch.object(window_module.Adw, "Dialog", None):
            with self.assertRaisesRegex(RuntimeError, "libadwaita 1.5"):
                MainWindow._require_clip_dialog_support()

    def test_cache_stats_are_collected_on_a_worker_thread(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions)
        started = threading.Event()
        release = threading.Event()
        applied = threading.Event()
        thread_names = []
        stats = SimpleNamespace(entries=4, bytes=4096)
        captured = []

        def collect():
            thread_names.append(threading.current_thread().name)
            started.set()
            self.assertTrue(release.wait(5))
            return stats

        def idle_add(callback, *args):
            captured.append((callback, args))
            applied.set()
            return 0

        suggestions.cache_stats = collect
        with mock.patch.object(
            window_module.GLib, "idle_add", side_effect=idle_add
        ):
            MainWindow._request_cache_stats(window)
            self.assertTrue(started.wait(5))
            self.assertEqual(
                thread_names, ["fanart-sort-cache-stats"]
            )
            release.set()
            self.assertTrue(applied.wait(5))

        callback, args = captured[0]
        callback(*args)
        self.assertIs(window._cache_stats, stats)

    def test_clear_confirmation_never_fetches_stats_synchronously(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions, cache_stats=None)
        dialogs = []
        window._confirm_clip_action = (
            lambda heading, body, label, callback: dialogs.append(
                (heading, body, label, callback)
            )
        )
        window._toast = lambda message, timeout=2: None

        MainWindow._on_clear_cache_clicked(window)

        self.assertEqual(suggestions.cache_stats_calls, 0)
        self.assertEqual(len(dialogs), 1)
        self.assertEqual(dialogs[0][0], "Delete embedding cache?")
        self.assertIn("Delete the embedding cache?", dialogs[0][1])
        self.assertEqual(dialogs[0][2], "Delete")

    def test_clear_confirmation_handles_bytes_without_entries(self):
        suggestions = self.FakeSuggestions(installed=True)
        stats = SimpleNamespace(entries=0, bytes=2048)
        window = self.make_window(suggestions, cache_stats=stats)
        dialogs = []
        window._confirm_clip_action = (
            lambda heading, body, label, callback: dialogs.append(body)
        )

        MainWindow._on_clear_cache_clicked(window)

        self.assertEqual(len(dialogs), 1)
        self.assertIn("cached embedding files", dialogs[0])
        self.assertIn("2 KB", dialogs[0])

    def test_clear_success_resets_panel_without_rescanning(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions)
        calls = []
        window._cancel_suggestions = lambda: calls.append("cancel")
        window._render_suggestion_rows = (
            lambda matches: calls.append(("rows", matches))
        )
        window._set_suggestion_action = (
            lambda label, mode: calls.append(("action", label, mode))
        )
        window._toast = lambda message, timeout=2: calls.append(
            ("toast", message)
        )

        def start_maintenance(heading, work, done, *, destructive=False):
            calls.append(("maintenance", destructive))
            done(work())

        window._start_clip_maintenance = start_maintenance

        MainWindow._clear_cache_confirmed(window, suggestions)

        self.assertEqual(suggestions.clear_calls, 1)
        self.assertIn("cancel", calls)
        self.assertIn(("maintenance", True), calls)
        self.assertIn(("rows", ()), calls)
        self.assertIn(("action", None, None), calls)
        self.assertEqual(
            window.suggestion_status.text,
            "Embedding cache deleted. Use Rescan files to rebuild suggestions.",
        )
        self.assertTrue(window.suggestion_spinner.stopped)
        self.assertFalse(window.suggestion_spinner.visible)
        self.assertFalse(window.suggestion_progress.visible)
        self.assertFalse(window.suggestion_cancel_button.visible)
        self.assertEqual(suggestions.request_scan_calls, 0)

    def test_clear_only_never_rescans_files(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions)
        rescans = []
        window.refresh_files = lambda: rescans.append(True)
        window._cancel_suggestions = lambda: None
        window._show_suggestion_notice = lambda message: None
        window._toast = lambda message, timeout=2: None

        def start_maintenance(heading, work, done, *, destructive=False):
            done(work())

        window._start_clip_maintenance = start_maintenance

        MainWindow._clear_cache_confirmed(window, suggestions)

        self.assertEqual(suggestions.clear_calls, 1)
        self.assertEqual(rescans, [])

    def test_delete_and_rescan_confirms_with_heading_and_body(self):
        suggestions = self.FakeSuggestions(installed=True)
        stats = SimpleNamespace(entries=3, bytes=4096)
        window = self.make_window(suggestions, cache_stats=stats)
        dialogs = []
        window._confirm_clip_action = (
            lambda heading, body, label, callback: dialogs.append(
                (heading, body, label, callback)
            )
        )

        MainWindow._on_delete_cache_and_rescan_clicked(window)

        self.assertEqual(len(dialogs), 1)
        heading, body, label, _callback = dialogs[0]
        self.assertEqual(heading, "Delete embedding cache and rescan?")
        self.assertIn("Delete 3 cached embeddings", body)
        self.assertIn("4.1 KB", body)
        self.assertEqual(label, "Delete and rescan")

    def test_delete_and_rescan_with_unknown_stats_uses_generic_body(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions, cache_stats=None)
        dialogs = []
        window._confirm_clip_action = (
            lambda heading, body, label, callback: dialogs.append(body)
        )

        MainWindow._on_delete_cache_and_rescan_clicked(window)

        self.assertEqual(len(dialogs), 1)
        self.assertIn("Delete the embedding cache?", dialogs[0])

    def test_delete_and_rescan_clears_then_rescans(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(
            suggestions, cache_stats=SimpleNamespace(entries=2, bytes=20)
        )
        calls = []
        window._cancel_suggestions = lambda: calls.append("cancel")
        window._show_suggestion_notice = lambda message: calls.append(
            ("notice", message)
        )
        window._toast = lambda message, timeout=2: calls.append(
            ("toast", message)
        )
        window.refresh_files = lambda: calls.append("refresh")

        def start_maintenance(heading, work, done, *, destructive=False):
            calls.append(("maintenance", destructive))
            done(work())

        window._start_clip_maintenance = start_maintenance

        MainWindow._delete_cache_and_rescan_confirmed(window, suggestions)

        self.assertEqual(suggestions.clear_calls, 1)
        self.assertIn(("maintenance", True), calls)
        self.assertIn("refresh", calls)
        self.assertLess(calls.index("cancel"), calls.index("refresh"))
        self.assertLess(
            calls.index(("maintenance", True)), calls.index("refresh")
        )

    def test_maintenance_done_runs_after_the_busy_flags_are_cleared(self):
        window = self.make_window(self.FakeSuggestions(installed=True))
        window._clip_maintenance_running = True
        window._clip_destructive_running = True
        window._refresh_clip_dialog = lambda: None
        window._request_cache_stats = lambda: None
        window._show_error = lambda heading, body: None
        observed = []

        MainWindow._finish_clip_maintenance(
            window,
            "Couldn't delete the embedding cache",
            None,
            None,
            lambda _result: observed.append(
                (
                    window._clip_maintenance_running,
                    window._clip_destructive_running,
                )
            ),
        )

        self.assertEqual(observed, [(False, False)])
        self.assertFalse(window._clip_maintenance_running)
        self.assertFalse(window._clip_destructive_running)

    def test_clear_failure_does_not_run_the_done_callback(self):
        window = self.make_window(self.FakeSuggestions(installed=True))
        window._clip_maintenance_running = True
        window._clip_destructive_running = True
        window._refresh_clip_dialog = lambda: None
        window._request_cache_stats = lambda: None
        errors = []
        window._show_error = lambda heading, body: errors.append(
            (heading, body)
        )
        done_calls = []

        MainWindow._finish_clip_maintenance(
            window,
            "Couldn't delete the embedding cache",
            None,
            "disk full",
            lambda _result: done_calls.append(True),
        )

        self.assertEqual(done_calls, [])
        self.assertEqual(
            errors,
            [("Couldn't delete the embedding cache", "disk full")],
        )
        self.assertFalse(window._clip_maintenance_running)
        self.assertFalse(window._clip_destructive_running)

    def test_maintenance_failure_runs_the_optional_error_callback(self):
        window = self.make_window(self.FakeSuggestions(installed=True))
        window._clip_maintenance_running = True
        window._clip_destructive_running = True
        window._refresh_clip_dialog = lambda: None
        window._request_cache_stats = lambda: None
        errors = []
        window._show_error = lambda heading, body: errors.append(
            (heading, body)
        )
        done_calls = []
        error_calls = []

        MainWindow._finish_clip_maintenance(
            window,
            "Couldn't update the embedding cache",
            None,
            "disk full",
            lambda _result: done_calls.append(True),
            error_calls.append,
        )

        self.assertEqual(done_calls, [])
        self.assertEqual(error_calls, ["disk full"])
        self.assertEqual(
            errors,
            [("Couldn't update the embedding cache", "disk full")],
        )
        self.assertFalse(window._clip_maintenance_running)

    def test_empty_delete_and_rescan_skips_clear_and_still_rescans(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(
            suggestions, cache_stats=SimpleNamespace(entries=0, bytes=0)
        )
        calls = []
        window.refresh_files = lambda: calls.append("refresh")
        window._toast = lambda message, timeout=2: calls.append(
            ("toast", message)
        )
        window._confirm_clip_action = (
            lambda *args, **kwargs: calls.append("confirm")
        )

        MainWindow._on_delete_cache_and_rescan_clicked(window)

        self.assertEqual(suggestions.clear_calls, 0)
        self.assertEqual(calls[0][0], "toast")
        self.assertIn("already empty", calls[0][1])
        self.assertEqual(calls[1], "refresh")
        self.assertNotIn("confirm", calls)

    def test_download_without_request_shows_the_terminal_message(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions)
        window._render_suggestion_rows = lambda matches: None
        window._set_suggestion_action = lambda label, mode: None
        update = SuggestionUpdate(
            phase=PHASE_READY,
            query=None,
            message=(
                "CLIP model installed. Rescan files to rebuild suggestions."
            ),
            complete=True,
        )

        MainWindow._render_suggestion_update(window, update, ())

        self.assertEqual(
            window.suggestion_status.text,
            "CLIP model installed. Rescan files to rebuild suggestions.",
        )
        self.assertFalse(update.is_busy)

    def test_scheduling_is_blocked_with_a_notice_during_maintenance(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions)
        window._suggestion_timer_id = None
        window.images = [Path("/tmp/source/a.jpg")]
        window.dest_root = Path("/tmp/dest")
        window.stack = SimpleNamespace(
            get_visible_child_name=lambda: "viewer"
        )
        window._render_suggestion_rows = lambda matches: None
        window._set_suggestion_action = (
            lambda label, mode: None
        )
        window._clip_destructive_running = True

        MainWindow._schedule_suggestions(window)

        self.assertIsNone(window._suggestion_timer_id)
        self.assertEqual(
            window.suggestion_status.text,
            "CLIP maintenance is running…",
        )
        self.assertFalse(window.suggestion_spinner.visible)
        self.assertEqual(suggestions.request_scan_calls, 0)

    def test_rescan_is_guarded_during_destructive_maintenance(self):
        suggestions = self.FakeSuggestions(installed=True)
        window = self.make_window(suggestions)
        window._clip_destructive_running = True
        window.folder = Path("/tmp/source")
        window.images = [Path("/tmp/source/a.jpg")]
        window.index = 0
        toasts = []
        window._toast = lambda message, timeout=2: toasts.append(message)

        MainWindow.refresh_files(window)

        self.assertEqual(toasts, ["Wait for CLIP maintenance to finish."])
        self.assertEqual(suggestions.request_scan_calls, 0)


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class FolderSearchActivateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dest = self.root / "dest"
        self.source = self.dest / "Unsorted"
        self.source.mkdir(parents=True)
        self.image = self.source / "pic.jpg"
        self.image.write_bytes(b"image")

        self.window = MainWindow.__new__(MainWindow)
        self.window.dest_root = self.dest
        self.window.folder = self.source
        self.window.images = [self.image]
        self.window._dest_folders = []
        self.window._dest_folders_deep = []
        self.moves = []
        self.toasts = []
        self.errors = []
        self.search_text = ""

        self.window.folder_search = SimpleNamespace(
            get_text=lambda: self.search_text,
            set_text=self._set_search_text,
        )
        self.window._move_to = lambda target: self.moves.append(target)
        self.window._toast = (
            lambda message, timeout=2: self.toasts.append(message)
        )
        self.window._show_error = (
            lambda heading, body: self.errors.append((heading, body))
        )
        self.window._refresh_dest_folders = lambda: None

    def _set_search_text(self, value):
        self.search_text = value

    def activate(self, text):
        self.search_text = text
        MainWindow._on_folder_search_activate(self.window, None)

    def make_folder(self, name):
        folder = self.dest / name
        folder.mkdir()
        self.window._dest_folders.append(folder)
        self.window._dest_folders_deep.append(folder)
        return folder

    def make_nested_folder(self, *parts):
        folder = self.dest.joinpath(*parts)
        folder.mkdir(parents=True)
        self.window._dest_folders_deep.append(folder)
        return folder

    def test_exact_name_moves_without_creating(self):
        folder = self.make_folder("Hinata Shoyo")

        self.activate("hinata shoyo")

        self.assertEqual(self.moves, [folder])
        self.assertEqual(self.toasts, [])

    def test_nested_exact_name_moves_without_creating(self):
        folder = self.make_nested_folder("gachiakuta", "Tamsy")

        self.activate("tamsy")

        self.assertEqual(self.moves, [folder])
        self.assertEqual(self.toasts, [])
        self.assertFalse((self.dest / "tamsy").exists())

    def test_multiple_nested_exact_matches_do_not_move(self):
        self.make_nested_folder("A", "Tamsy")
        self.make_nested_folder("B", "Tamsy")

        self.activate("tamsy")

        self.assertEqual(self.moves, [])
        self.assertEqual(
            self.toasts,
            ["2 folders match — click one, or refine the search."],
        )

    def test_sole_partial_match_moves_without_creating(self):
        folder = self.make_folder("Hinata Shoyo")

        self.activate("hinata")

        self.assertEqual(self.moves, [folder])
        self.assertFalse((self.dest / "hinata").exists())

    def test_nested_sole_partial_match_moves_without_creating(self):
        folder = self.make_nested_folder("gachiakuta", "Tamsy")

        self.activate("tams")

        self.assertEqual(self.moves, [folder])
        self.assertFalse((self.dest / "tams").exists())

    def test_multiple_partial_matches_do_not_create(self):
        self.make_folder("Hinata Shoyo")
        self.make_folder("Hinata Noya")

        self.activate("hinata")

        self.assertEqual(self.moves, [])
        self.assertFalse((self.dest / "hinata").exists())
        self.assertEqual(len(self.toasts), 1)
        self.assertIn("2 folders match", self.toasts[0])

    def test_no_match_creates_folder_and_moves(self):
        self.activate("example")

        created = self.dest / "example"
        self.assertTrue(created.is_dir())
        self.assertEqual(self.moves, [created])
        self.assertEqual(self.search_text, "")

    def test_invalid_name_is_rejected(self):
        self.activate("../escape")

        self.assertEqual(self.moves, [])
        self.assertFalse((self.root / "escape").exists())
        self.assertEqual(len(self.toasts), 1)

    def test_invalid_name_is_not_used_for_matching(self):
        self.make_folder("Art..Stuff")
        self.make_folder("foo.hidden")

        for query in (".", "..", ".hidden"):
            with self.subTest(query=query):
                self.moves.clear()
                self.toasts.clear()
                self.activate(query)
                self.assertEqual(self.moves, [])
                self.assertEqual(len(self.toasts), 1)

    def test_externally_created_folder_moves(self):
        external = self.dest / "External"
        external.mkdir()  # deliberately missing from _dest_folders

        self.activate("External")

        self.assertEqual(self.moves, [external])
        self.assertFalse((self.dest / "External (2)").exists())

    def test_source_folder_is_rejected(self):
        self.activate("Unsorted")

        self.assertEqual(self.moves, [])
        self.assertEqual(self.toasts, ["That's the folder being sorted."])

    def test_source_folder_case_variant_is_rejected(self):
        self.activate("unsorted")

        self.assertEqual(self.moves, [])
        self.assertEqual(self.toasts, ["That's the folder being sorted."])

    def test_create_and_move_rejects_source_case_variant(self):
        MainWindow._create_and_move(self.window, "unsorted")

        self.assertEqual(self.moves, [])
        self.assertEqual(self.toasts, ["That's the folder being sorted."])
        self.assertFalse((self.dest / "unsorted").exists())

    def test_create_offer_hides_source_and_existing_entries(self):
        (self.dest / "notes.txt").write_text("x", encoding="utf-8")

        self.assertIsNone(
            MainWindow._create_name_for_query(self.window, "Unsorted")
        )
        self.assertIsNone(
            MainWindow._create_name_for_query(self.window, "unsorted")
        )
        self.assertIsNone(
            MainWindow._create_name_for_query(self.window, "notes.txt")
        )

    def test_nested_name_does_not_block_a_top_level_create_offer(self):
        self.make_nested_folder("gachiakuta", "Tamsy")

        self.assertEqual(
            MainWindow._create_name_for_query(self.window, "Tamsy"),
            "Tamsy",
        )

    def test_create_offer_requires_no_exact_match(self):
        self.make_folder("Hinata Shoyo")

        self.assertEqual(
            MainWindow._create_name_for_query(self.window, "hinata"),
            "hinata",
        )
        self.assertIsNone(
            MainWindow._create_name_for_query(
                self.window, "Hinata Shoyo"
            )
        )
        self.assertIsNone(
            MainWindow._create_name_for_query(self.window, ".hidden")
        )
        self.assertIsNone(
            MainWindow._create_name_for_query(self.window, "")
        )


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class RemovePhotoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.images = []
        for name in ("a.jpg", "b.jpg", "c.jpg"):
            path = self.source / name
            path.write_bytes(b"image")
            self.images.append(path)

    def make_window(self, images, index=0):
        window = MainWindow.__new__(MainWindow)
        window.folder = self.source
        window.images = list(images)
        window.index = index
        self.trashed = []
        self.shown = []
        self.no_images_left = 0
        self.toasts = []
        self.errors = []

        window._trash_image = lambda path: self.trashed.append(path)
        window._show_current = lambda: self.shown.append(
            (list(window.images), window.index)
        )
        window._show_no_images_left = self._record_no_images_left
        window._toast = (
            lambda message, timeout=2: self.toasts.append(message)
        )
        window._show_error = (
            lambda heading, body: self.errors.append((heading, body))
        )
        return window

    def _record_no_images_left(self):
        self.no_images_left += 1

    def test_removes_current_image_and_shows_next(self):
        window = self.make_window(self.images, index=1)
        current = window.images[1]

        MainWindow.remove_current(window)

        self.assertEqual(self.trashed, [current])
        self.assertNotIn(current, window.images)
        self.assertEqual(window.images, [self.images[0], self.images[2]])
        self.assertEqual(window.index, 1)
        self.assertEqual(self.shown[-1][0][1], self.images[2])
        self.assertEqual(self.toasts, [f"Moved {current.name} to Trash"])
        self.assertEqual(self.no_images_left, 0)

    def test_removing_last_image_clamps_index(self):
        window = self.make_window(self.images, index=2)

        MainWindow.remove_current(window)

        self.assertEqual(window.index, 1)
        self.assertEqual(window.images[window.index], self.images[1])
        self.assertEqual(self.no_images_left, 0)

    def test_removing_only_image_shows_the_empty_state(self):
        window = self.make_window([self.images[0]])

        MainWindow.remove_current(window)

        self.assertEqual(window.images, [])
        self.assertEqual(window.index, 0)
        self.assertEqual(self.no_images_left, 1)
        self.assertEqual(self.shown, [])
        self.assertEqual(self.toasts, ["Moved a.jpg to Trash"])

    def test_trash_failure_keeps_the_image_and_reports_the_error(self):
        window = self.make_window(self.images, index=1)

        def fail(_path):
            raise OSError("permission denied")

        window._trash_image = fail

        MainWindow.remove_current(window)

        self.assertEqual(window.images, self.images)
        self.assertEqual(window.index, 1)
        self.assertEqual(self.shown, [])
        self.assertEqual(self.no_images_left, 0)
        self.assertEqual(self.toasts, [])
        self.assertEqual(
            self.errors,
            [("Couldn't remove the image", "permission denied")],
        )

    def test_removing_without_images_does_nothing(self):
        window = self.make_window([])

        MainWindow.remove_current(window)

        self.assertEqual(self.trashed, [])
        self.assertEqual(self.shown, [])
        self.assertEqual(self.no_images_left, 0)

    def test_trash_image_reports_a_false_return_as_an_error(self):
        class FakeFile:
            def trash(self, cancellable=None):
                return False

        fake_gio = SimpleNamespace(
            File=SimpleNamespace(new_for_path=lambda _path: FakeFile())
        )
        with mock.patch.object(window_module, "Gio", fake_gio):
            with self.assertRaises(OSError):
                MainWindow._trash_image(self.images[0])

    def test_glib_trash_error_keeps_the_image_and_reports_the_error(self):
        window = self.make_window(self.images, index=1)
        error = GLib.Error.new_literal(
            Gio.io_error_quark(),
            "trash is not supported here",
            Gio.IOErrorEnum.NOT_SUPPORTED,
        )

        def fail(_path):
            raise error

        window._trash_image = fail

        MainWindow.remove_current(window)

        self.assertEqual(window.images, self.images)
        self.assertEqual(window.index, 1)
        self.assertEqual(self.shown, [])
        self.assertEqual(self.toasts, [])
        self.assertEqual(
            self.errors,
            [
                (
                    "Couldn't remove the image",
                    "trash is not supported here",
                )
            ],
        )

    def test_no_images_left_state_has_its_own_message(self):
        window = MainWindow.__new__(MainWindow)
        window.folder = self.source
        window._suggestion_timer_id = None
        window._suggestions = None
        state = {}
        window.picture = SimpleNamespace(
            set_paintable=lambda value: state.update(paintable=value)
        )
        window.sidebar = SimpleNamespace(
            set_visible=lambda value: state.update(sidebar=value)
        )
        window.empty_page = SimpleNamespace(
            set_icon_name=lambda value: state.update(icon=value),
            set_title=lambda value: state.update(title=value),
            set_description=lambda value: state.update(
                description=value
            ),
        )
        window.stack = SimpleNamespace(
            set_visible_child_name=lambda value: state.update(stack=value)
        )

        MainWindow._show_no_images_left(window)

        self.assertEqual(state["icon"], "user-trash-symbolic")
        self.assertEqual(state["title"], "No images left")
        self.assertIn(self.source.name, state["description"])
        self.assertFalse(state["sidebar"])
        self.assertEqual(state["stack"], "empty")
        self.assertIsNone(state["paintable"])


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class FocusClickTests(unittest.TestCase):
    class FakeWidget:
        def __init__(self, parent=None):
            self.parent = parent

        def get_parent(self):
            return self.parent

    def test_widget_inside_itself_and_ancestors(self):
        ancestor = self.FakeWidget()
        child = self.FakeWidget(ancestor)
        grandchild = self.FakeWidget(child)

        self.assertTrue(
            MainWindow._widget_is_within(grandchild, ancestor)
        )
        self.assertTrue(MainWindow._widget_is_within(child, child))

    def test_widget_outside_is_not_inside(self):
        ancestor = self.FakeWidget()
        sibling = self.FakeWidget()

        self.assertFalse(MainWindow._widget_is_within(sibling, ancestor))
        self.assertFalse(MainWindow._widget_is_within(None, ancestor))


@unittest.skipIf(MainWindow is None, "GTK/libadwaita is not available")
class WindowPressedTests(unittest.TestCase):
    class Widget:
        def __init__(self, parent=None):
            self.parent = parent
            self.selected = ()
            self.selection = None

        def get_parent(self):
            return self.parent

        def get_selection_bounds(self):
            return self.selected

        def select_region(self, start, end):
            self.selection = (start, end)

    class Entry(Widget):
        pass

    class SearchEntry(Widget):
        pass

    class Text(Widget):
        pass

    def setUp(self):
        self.focus_calls = []
        self.window = MainWindow.__new__(MainWindow)
        self.window.set_focus = self.focus_calls.append
        self.fake_gtk = SimpleNamespace(
            Entry=self.Entry,
            SearchEntry=self.SearchEntry,
            Text=self.Text,
            PickFlags=SimpleNamespace(DEFAULT=0),
        )

    def press(self, focus, clicked):
        self.window.get_focus = lambda: focus
        self.window.pick = lambda _x, _y, _flags: clicked
        with mock.patch.object(window_module, "Gtk", self.fake_gtk):
            MainWindow._on_window_pressed(
                self.window, None, 1, 0.0, 0.0
            )

    def test_click_on_entry_padding_keeps_focus(self):
        entry = self.Entry()
        focus = self.Text(entry)

        self.press(focus, entry)

        self.assertEqual(self.focus_calls, [])

    def test_click_on_entry_icon_keeps_focus(self):
        entry = self.SearchEntry()
        focus = self.Text(entry)
        icon = self.Widget(entry)

        self.press(focus, icon)

        self.assertEqual(self.focus_calls, [])

    def test_click_outside_the_focused_entry_clears_focus(self):
        entry = self.Entry()
        focus = self.Text(entry)
        outside = self.Widget()

        self.press(focus, outside)

        self.assertEqual(self.focus_calls, [None])

    def test_click_outside_collapses_the_selection(self):
        entry = self.Entry()
        entry.selected = (1, 4)
        focus = self.Text(entry)
        outside = self.Widget()

        self.press(focus, outside)

        self.assertEqual(entry.selection, (4, 4))

    def test_click_on_another_entry_clears_focus(self):
        entry = self.Entry()
        focus = self.Text(entry)
        other = self.SearchEntry()
        other_text = self.Text(other)

        self.press(focus, other_text)

        self.assertEqual(self.focus_calls, [None])

    def test_click_on_breadcrumb_pencil_keeps_focus(self):
        class FakeBreadcrumb(self.Widget):
            pass

        bar = FakeBreadcrumb()
        entry = self.Entry(bar)
        focus = self.Text(entry)
        pencil = self.Widget(bar)

        with mock.patch.object(
            window_module, "BreadcrumbBar", FakeBreadcrumb
        ):
            self.press(focus, pencil)

        self.assertEqual(self.focus_calls, [])

    def test_non_text_focus_is_ignored(self):
        self.window.get_focus = lambda: self.Widget()
        self.window.pick = lambda *args: self.fail("pick must not run")
        with mock.patch.object(window_module, "Gtk", self.fake_gtk):
            MainWindow._on_window_pressed(
                self.window, None, 1, 0.0, 0.0
            )

        self.assertEqual(self.focus_calls, [])


if __name__ == "__main__":
    unittest.main()
