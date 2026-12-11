"""Main-window loading, refresh, memory and folder-tree tests."""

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


if __name__ == "__main__":
    unittest.main()
