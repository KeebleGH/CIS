"""Destination breadcrumb and folder-search activation tests."""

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
        with mock.patch.object(input_module, "Gtk", fake_gtk):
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


if __name__ == "__main__":
    unittest.main()
