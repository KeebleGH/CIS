"""Headless tests for deferred folder-row clicks.

Widgets are replaced with small fakes so the click policy can be exercised
without a display, following the direct-handler style of test_dest_tree.py.
"""

import contextlib
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import gi

    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    from gi.repository import Gdk, Gtk

    from cis.click_dispatch import HeldClickDispatcher
    from cis.window import MainWindow
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    Gdk = None  # type: ignore[assignment]
    Gtk = None  # type: ignore[assignment]
    HeldClickDispatcher = None  # type: ignore[assignment]
    MainWindow = None  # type: ignore[assignment]


class FakeWidget:
    def __init__(self, *_args, **_kwargs):
        self.children = []
        self.handlers = {}
        self.controllers = []

    def add_css_class(self, *_args):
        pass

    def set_halign(self, *_args):
        pass

    def set_hexpand(self, *_args):
        pass

    def set_tooltip_text(self, *_args):
        pass

    def set_ellipsize(self, *_args):
        pass

    def append(self, child):
        self.children.append(child)

    def set_child(self, child):
        self.child = child

    def connect(self, signal, handler):
        self.handlers[signal] = handler

    def add_controller(self, controller):
        self.controllers.append(controller)


class FakeButton(FakeWidget):
    pass


class FakeGesture:
    def __init__(self):
        self.handlers = {}
        self.button = None
        self.phase = None

    def set_button(self, button):
        self.button = button

    def set_propagation_phase(self, phase):
        self.phase = phase

    def connect(self, signal, handler):
        self.handlers[signal] = handler


def fake_gtk():
    fake = SimpleNamespace(
        Button=FakeButton,
        Box=FakeWidget,
        Label=FakeWidget,
        Image=SimpleNamespace(
            new_from_icon_name=lambda *_args: FakeWidget()
        ),
        GestureClick=FakeGesture,
        Align=Gtk.Align,
        Orientation=Gtk.Orientation,
        PropagationPhase=Gtk.PropagationPhase,
    )

    @contextlib.contextmanager
    def patched():
        with mock.patch("cis.ui.destination.Gtk", fake), \
                mock.patch("cis.ui.suggestion_panel.Gtk", fake):
            yield fake

    return patched()


@unittest.skipIf(
    HeldClickDispatcher is None, "GTK is not available"
)
class HeldClickDispatcherTests(unittest.TestCase):
    def make(self, *, double=True):
        singles = []
        doubles = []
        dispatcher = HeldClickDispatcher(
            singles.append, doubles.append if double else None
        )
        return dispatcher, singles, doubles

    @staticmethod
    def release(dispatcher, path, gesture, n_press=1):
        dispatcher.click(path, gesture, n_press)

    def test_single_click_sends_when_the_gesture_window_elapses(self):
        dispatcher, singles, doubles = self.make()
        gesture = object()
        folder = Path("/tmp/Art")

        self.release(dispatcher, folder, gesture)

        self.assertEqual(singles, [])
        dispatcher.stopped(gesture)
        self.assertEqual(singles, [folder])
        self.assertEqual(doubles, [])
        self.assertIsNone(dispatcher.pending)

    def test_double_click_drops_the_pending_click_and_reroots(self):
        dispatcher, singles, doubles = self.make()
        gesture = object()
        folder = Path("/tmp/Art")

        self.release(dispatcher, folder, gesture)
        self.release(dispatcher, folder, gesture, n_press=2)
        dispatcher.stopped(gesture)

        self.assertEqual(singles, [])
        self.assertEqual(doubles, [folder])
        self.assertIsNone(dispatcher.pending)

    def test_clicking_another_row_flushes_the_held_send_first(self):
        dispatcher, singles, doubles = self.make()
        gesture_a = object()
        gesture_b = object()
        folder_a = Path("/tmp/Art")
        folder_b = Path("/tmp/Other")

        self.release(dispatcher, folder_a, gesture_a)
        self.release(dispatcher, folder_b, gesture_b)

        self.assertEqual(singles, [folder_a])
        dispatcher.stopped(gesture_a)
        self.assertEqual(singles, [folder_a])

        dispatcher.stopped(gesture_b)
        self.assertEqual(singles, [folder_a, folder_b])
        self.assertEqual(doubles, [])

    def test_double_clicking_another_row_flushes_then_reroots(self):
        dispatcher, singles, doubles = self.make()
        gesture_a = object()
        gesture_b = object()
        folder_a = Path("/tmp/Art")
        folder_b = Path("/tmp/Other")

        self.release(dispatcher, folder_a, gesture_a)
        self.release(dispatcher, folder_b, gesture_b)
        self.release(dispatcher, folder_b, gesture_b, n_press=2)
        dispatcher.stopped(gesture_a)
        dispatcher.stopped(gesture_b)

        self.assertEqual(singles, [folder_a])
        self.assertEqual(doubles, [folder_b])
        self.assertIsNone(dispatcher.pending)

    def test_cancel_drops_only_the_owning_gestures_click(self):
        dispatcher, singles, doubles = self.make()
        gesture = object()
        other = object()
        folder = Path("/tmp/Art")

        self.release(dispatcher, folder, gesture)
        dispatcher.cancelled(other)
        dispatcher.stopped(gesture)
        self.assertEqual(singles, [folder])

        self.release(dispatcher, folder, gesture)
        dispatcher.cancelled(gesture)
        dispatcher.stopped(gesture)
        self.assertEqual(singles, [folder])
        self.assertIsNone(dispatcher.pending)

    def test_stale_gesture_signals_are_ignored(self):
        dispatcher, singles, doubles = self.make()
        gesture = object()
        folder = Path("/tmp/Art")

        self.release(dispatcher, folder, gesture)
        dispatcher.stopped(object())
        dispatcher.cancelled(object())
        self.assertEqual(singles, [])
        self.assertIsNotNone(dispatcher.pending)

        dispatcher.stopped(gesture)
        self.assertEqual(singles, [folder])

    def test_activation_drops_a_pending_click_on_the_same_row(self):
        dispatcher, singles, doubles = self.make()
        gesture = object()
        folder = Path("/tmp/Art")

        self.release(dispatcher, folder, gesture)
        dispatcher.activate(folder)

        self.assertEqual(singles, [])
        self.assertEqual(doubles, [folder])
        self.assertIsNone(dispatcher.pending)

    def test_activation_flushes_another_rows_pending_click(self):
        dispatcher, singles, doubles = self.make()
        gesture = object()
        folder_a = Path("/tmp/Art")
        folder_b = Path("/tmp/Other")

        self.release(dispatcher, folder_a, gesture)
        dispatcher.activate(folder_b)

        self.assertEqual(singles, [folder_a])
        self.assertEqual(doubles, [folder_b])
        self.assertIsNone(dispatcher.pending)

    def test_immediate_activation_without_a_double_policy(self):
        dispatcher, singles, doubles = self.make(double=False)
        folder = Path("/tmp/Art")

        dispatcher.click(folder, object(), 1)
        dispatcher.activate(folder)

        self.assertEqual(singles, [folder, folder])
        self.assertEqual(doubles, [])

    def test_keyboard_send_absorbs_a_pending_click_on_the_same_row(self):
        dispatcher, singles, doubles = self.make()
        gesture = object()
        folder = Path("/tmp/Art")

        self.release(dispatcher, folder, gesture)
        dispatcher.send_now(folder)
        dispatcher.stopped(gesture)

        self.assertEqual(singles, [folder])
        self.assertIsNone(dispatcher.pending)


@unittest.skipIf(
    MainWindow is None, "GTK/libadwaita is not available"
)
class FolderRowButtonTests(unittest.TestCase):
    def setUp(self):
        self.moves = []
        self.reroots = []
        self.window = MainWindow.__new__(MainWindow)
        self.window._move_to = self.moves.append
        self.window._on_dest_crumb_activated = (
            lambda path: self.reroots.append(path) or True
        )
        self.window._suggestion_parent_label = lambda _folder: None

    def folder_button(self, folder):
        with fake_gtk():
            return MainWindow._make_folder_button(self.window, folder)

    def suggestion_button(self, folder):
        match = SimpleNamespace(
            folder=folder,
            best_image=None,
            best_score=0.5,
            score=0.5,
            image_count=2,
        )
        with fake_gtk():
            return MainWindow._make_suggestion_button(
                self.window, 1, match
            )

    @staticmethod
    def release(button, n_press=1, index=0):
        gesture = button.controllers[index]
        gesture.handlers["released"](
            gesture, n_press, 0.0, 0.0
        )
        return gesture

    def test_row_gesture_runs_before_the_button_claims_the_click(self):
        button = self.folder_button(Path("/tmp/Art"))
        gesture = button.controllers[0]

        self.assertEqual(gesture.phase, Gtk.PropagationPhase.CAPTURE)
        self.assertEqual(gesture.button, Gdk.BUTTON_PRIMARY)
        self.assertNotIn("clicked", button.handlers)

    def test_search_result_rows_hold_then_send_a_single_click(self):
        folder = Path("/tmp/Art")
        button = self.folder_button(folder)

        gesture = self.release(button)
        self.assertEqual(self.moves, [])

        gesture.handlers["stopped"](gesture)
        self.assertEqual(self.moves, [folder])
        self.assertEqual(self.reroots, [])

    def test_suggestion_rows_hold_then_send_a_single_click(self):
        folder = Path("/tmp/Other")
        button = self.suggestion_button(folder)

        gesture = self.release(button)
        self.assertEqual(self.moves, [])

        gesture.handlers["stopped"](gesture)
        self.assertEqual(self.moves, [folder])
        self.assertEqual(self.reroots, [])

    def test_search_result_rows_reroot_on_a_double_click(self):
        folder = Path("/tmp/Art")
        button = self.folder_button(folder)

        gesture = self.release(button)
        self.release(button, n_press=2)
        gesture.handlers["stopped"](gesture)

        self.assertEqual(self.moves, [])
        self.assertEqual(self.reroots, [folder])

    def test_suggestion_rows_reroot_on_a_double_click(self):
        folder = Path("/tmp/Other")
        button = self.suggestion_button(folder)

        gesture = self.release(button)
        self.release(button, n_press=2)
        gesture.handlers["stopped"](gesture)

        self.assertEqual(self.moves, [])
        self.assertEqual(self.reroots, [folder])

    def test_clicking_another_row_flushes_the_held_send(self):
        folder_a = Path("/tmp/Art")
        folder_b = Path("/tmp/Other")
        button_a = self.folder_button(folder_a)
        button_b = self.folder_button(folder_b)

        gesture_a = self.release(button_a)
        self.release(button_b)
        self.assertEqual(self.moves, [folder_a])

        gesture_a.handlers["stopped"](gesture_a)
        self.assertEqual(self.moves, [folder_a])

        gesture_b = button_b.controllers[0]
        gesture_b.handlers["stopped"](gesture_b)
        self.assertEqual(self.moves, [folder_a, folder_b])
        self.assertEqual(self.reroots, [])

    def test_double_clicking_another_row_flushes_then_reroots(self):
        folder_a = Path("/tmp/Art")
        folder_b = Path("/tmp/Other")
        button_a = self.folder_button(folder_a)
        button_b = self.folder_button(folder_b)

        self.release(button_a)
        self.release(button_b)
        self.release(button_b, n_press=2)
        self.assertEqual(self.moves, [folder_a])
        self.assertEqual(self.reroots, [folder_b])

    def test_cancel_drops_the_pending_click_without_sending(self):
        folder = Path("/tmp/Art")
        button = self.folder_button(folder)

        gesture = self.release(button)
        gesture.handlers["cancel"](gesture, None)
        gesture.handlers["stopped"](gesture)

        self.assertEqual(self.moves, [])
        self.assertEqual(self.reroots, [])

    def test_stale_gesture_signals_do_not_drop_or_send(self):
        folder = Path("/tmp/Art")
        button = self.folder_button(folder)
        gesture = self.release(button)

        stale = FakeGesture()
        gesture.handlers["stopped"](stale)
        gesture.handlers["cancel"](stale, None)
        self.assertEqual(self.moves, [])

        gesture.handlers["stopped"](gesture)
        self.assertEqual(self.moves, [folder])

    def test_keyboard_activation_sends_immediately(self):
        folder = Path("/tmp/Art")
        button = self.folder_button(folder)

        button.handlers["activate"](button)

        self.assertEqual(self.moves, [folder])
        self.assertEqual(self.reroots, [])
        self.assertIn("released", button.controllers[0].handlers)

    def test_keyboard_activation_absorbs_a_pending_click(self):
        folder = Path("/tmp/Art")
        button = self.folder_button(folder)

        gesture = self.release(button)
        button.handlers["activate"](button)
        gesture.handlers["stopped"](gesture)

        self.assertEqual(self.moves, [folder])

    def test_row_factories_use_the_shared_wiring(self):
        folder_source = inspect.getsource(MainWindow._make_folder_button)
        suggestion_source = inspect.getsource(
            MainWindow._make_suggestion_button
        )

        self.assertIn(
            "self._wire_folder_row(button, folder)", folder_source
        )
        self.assertIn(
            "self._wire_folder_row(button, match.folder)",
            suggestion_source,
        )
        self.assertNotIn("_move_to", folder_source)
        self.assertNotIn("_move_to", suggestion_source)

    def test_create_row_keeps_its_immediate_wiring(self):
        source = inspect.getsource(MainWindow._make_create_button)

        self.assertIn('"clicked"', source)
        self.assertIn("_create_and_move", source)
        self.assertNotIn("_wire_folder_row", source)


if __name__ == "__main__":
    unittest.main()
