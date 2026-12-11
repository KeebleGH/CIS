"""CLIP folder-filter and settings-dialog tests."""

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
            clip_filters_module.Adw, ActionRow=self.FakeFilterRow
        ), mock.patch.multiple(
            clip_filters_module.Gtk,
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
            clip_filters_module.Path, "home", return_value=home_link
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

        with mock.patch.object(clip_dialog_module.Adw, "Toast", FakeToast):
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
        with mock.patch.object(clip_dialog_module.Adw, "Dialog", None):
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
                thread_names, ["cis-cache-stats"]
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


if __name__ == "__main__":
    unittest.main()
