"""Deferred click handling shared by the folder trees and search rows.

A single click on a folder row moves the current image, but GTK only knows a
click was single after its double-click window closes.  The dispatcher holds
the click until the owning ``Gtk.GestureClick`` reports ``"stopped"``, drops it
when that gesture is cancelled, and turns the second release of a double click
into a re-root instead of a move.  A click on another row flushes the held one
first so sends keep their order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

PendingClick = tuple[Path, object]


class HeldClickDispatcher:
    """Hold first clicks and dispatch single or double folder-row clicks.

    ``on_double_click`` may be ``None`` for rows without a double-click policy
    (the source tree); those rows activate immediately on every click.
    """

    def __init__(
        self,
        on_single_click: Callable[[Path], None],
        on_double_click: Callable[[Path], None] | None = None,
    ) -> None:
        self._on_single_click = on_single_click
        self._on_double_click = on_double_click
        self.pending: PendingClick | None = None

    def click(
        self, path: Path | None, gesture: object, n_press: int
    ) -> None:
        """Handle a release from *gesture* on *path*.

        The first release is held.  A release with a double-click count drops
        the held click and re-roots instead, and a release on another row
        flushes that row's held click first.
        """

        if self._on_double_click is None:
            if path is not None:
                self._on_single_click(path)
            return

        if n_press >= 2:
            self._drop_for_double(gesture)
            if path is not None:
                self._on_double_click(path)
            return

        self.flush()
        if path is not None:
            self.pending = (path, gesture)

    def activate(self, path: Path) -> None:
        """Handle a ListView activation, which carries no click gesture.

        The ListView cancels the row gesture before routing a double click
        here, so a pending click on the same path is dropped without sending
        and a pending click on another path is sent first.
        """

        if self._on_double_click is None:
            self._on_single_click(path)
            return

        pending = self.pending
        if pending is not None:
            if pending[0] == path:
                self.pending = None
            else:
                self.flush()
        self._on_double_click(path)

    def send_now(self, path: Path) -> None:
        """Send *path* immediately, as keyboard activation does.

        A held click on the same row is absorbed into this send; one on a
        different row keeps its place and is sent first.
        """

        pending = self.pending
        if pending is not None and pending[0] == path:
            self.pending = None
        else:
            self.flush()
        self._on_single_click(path)

    def stopped(self, gesture: object) -> None:
        """The owning gesture's double-click window elapsed: send its click."""

        pending = self.pending
        if pending is None or pending[1] is not gesture:
            return
        self.pending = None
        self._on_single_click(pending[0])

    def cancelled(self, gesture: object) -> None:
        """GTK cancelled the owning gesture: drop its held click."""

        pending = self.pending
        if pending is not None and pending[1] is gesture:
            self.pending = None

    def flush(self) -> None:
        """Send a held click now because a later click superseded it."""

        pending = self.pending
        self.pending = None
        if pending is not None:
            self._on_single_click(pending[0])

    def _drop_for_double(self, gesture: object) -> None:
        pending = self.pending
        if pending is None:
            return
        if pending[1] is gesture:
            self.pending = None
        else:
            self.flush()
