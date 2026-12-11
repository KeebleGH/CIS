"""Suggestion filtering, scanning, shortcuts and cache relocation tests."""

from __future__ import annotations

from window_helpers import (
    Gdk,
    Gio,
    GLib,
    MainWindow,
    MoveRecord,
    PHASE_ERROR,
    PHASE_LOADING_MODEL,
    PHASE_MODEL_MISSING,
    PHASE_READY,
    SUGGESTION_LIMIT,
    Settings,
    SimpleNamespace,
    SuggestionMatch,
    SuggestionUpdate,
    Path,
    clip_dialog_module,
    clip_filters_module,
    destination_module,
    find_images,
    input_module,
    inspect,
    mock,
    resolve_path,
    sorting_module,
    suggestion_panel_module,
    tempfile,
    threading,
    unittest,
    window_module,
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
            suggestion_panel_module, "resolve_path", side_effect=OSError("gone")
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
            destination_module,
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

        with mock.patch.object(sorting_module.ml_env, "log"):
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

        with mock.patch.object(sorting_module.ml_env, "log"):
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


if __name__ == "__main__":
    unittest.main()
