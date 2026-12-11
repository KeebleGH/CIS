"""Shared imports and fakes for the split MainWindow tests."""

from __future__ import annotations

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
    import cis.ui.clip_dialog as clip_dialog_module
    import cis.ui.clip_filters as clip_filters_module
    import cis.ui.destination as destination_module
    import cis.ui.input as input_module
    import cis.ui.sorting as sorting_module
    import cis.ui.suggestion_panel as suggestion_panel_module
    import cis.window as window_module
    from cis.window import MainWindow
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    Gdk = None  # type: ignore[assignment]
    Gio = None  # type: ignore[assignment]
    GLib = None  # type: ignore[assignment]
    clip_dialog_module = None  # type: ignore[assignment]
    clip_filters_module = None  # type: ignore[assignment]
    destination_module = None  # type: ignore[assignment]
    input_module = None  # type: ignore[assignment]
    sorting_module = None  # type: ignore[assignment]
    suggestion_panel_module = None  # type: ignore[assignment]
    window_module = None  # type: ignore[assignment]
    MainWindow = None  # type: ignore[assignment]

from cis.core import MoveRecord, find_images, resolve_path
from cis.preferences import Settings
from cis.suggestions import (
    PHASE_ERROR,
    PHASE_LOADING_MODEL,
    PHASE_MODEL_MISSING,
    PHASE_READY,
    SUGGESTION_LIMIT,
    SuggestionMatch,
    SuggestionUpdate,
)
