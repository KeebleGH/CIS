"""Small GTK accessibility helpers shared by the window mixins."""

from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")

from gi.repository import Gtk


def set_accessible_label(widget: Gtk.Widget, text: str) -> None:
    """Set an accessible label, ignoring widgets without that support."""

    try:
        widget.update_property(
            [Gtk.AccessibleProperty.LABEL], [text]
        )
    except (AttributeError, TypeError):
        pass
