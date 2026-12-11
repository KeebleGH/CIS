"""Sorting and photo-removal tests."""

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
        with mock.patch.object(sorting_module, "Gio", fake_gio):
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


if __name__ == "__main__":
    unittest.main()
