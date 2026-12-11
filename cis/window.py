"""Main window: preview one image and move it into a destination folder."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gdk, GLib, GObject, Gtk, Pango

from . import ml_env
from .core import APP_DISPLAY_NAME, MoveRecord, find_images, resolve_path
from .preferences import Settings, load_settings, save_settings
from .source_tree import SourceTreePanel
from .ui.clip_dialog import _ClipDialogMixin
from .ui.clip_filters import _ClipFiltersMixin
from .ui.clip_maintenance import _ClipMaintenanceMixin
from .ui.destination import _DestinationMixin
from .ui.input import _InputMixin
from .ui.sidebar import _SidebarMixin
from .ui.sorting import _SortingMixin
from .ui.suggestion_panel import _SuggestionPanelMixin
from .suggestions import SuggestionController, SuggestionUpdate


class MainWindow(
    _ClipDialogMixin,
    _ClipFiltersMixin,
    _ClipMaintenanceMixin,
    _SuggestionPanelMixin,
    _DestinationMixin,
    _SortingMixin,
    _InputMixin,
    _SidebarMixin,
    Adw.ApplicationWindow,
):
    def __init__(
        self,
        application: Adw.Application,
        initial_folder: Path | None = None,
    ) -> None:
        super().__init__(
            application=application,
            title=APP_DISPLAY_NAME,
            default_width=1200,
            default_height=800,
        )
        self.folder: Path | None = None
        self.images: list[Path] = []
        self.index = 0
        self.sorted_count = 0
        self.dest_root: Path | None = None
        self._dest_root_auto = True
        self._dest_folders: list[Path] = []
        self._dest_folders_deep: list[Path] = []
        self._dest_error: str | None = None
        self._undo_stack: list[MoveRecord] = []

        self._closed = False
        self._suggestions: SuggestionController | None = None
        self._suggestion_timer_id: int | None = None
        self._suggestion_folders: list[Path] = []
        self._suggestion_action_mode: str | None = None
        self._last_suggestion_update: SuggestionUpdate | None = None
        self._suggestion_min_sequence = 0
        self._clip_maintenance_running = False
        self._clip_destructive_running = False
        self._cache_stats = None
        self._cache_stats_error = None
        self._cache_stats_request_id = 0

        # Load preferences before building the UI so the folder filters are
        # available from the first frame (and old files are read tolerantly).
        self._load_preferences()

        self._build_ui()
        self._install_css()

        self._suggestions = SuggestionController(
            on_update=self._queue_suggestion_update
        )
        self._refresh_clip_dialog()
        self._request_cache_stats()
        self.connect("close-request", self._on_close_request)
        self.connect("destroy", self._on_destroy)

        self._restore_last_folders(initial_folder)

    def _load_preferences(self) -> None:
        """Load persisted settings, falling back to defaults on failure."""

        try:
            settings = load_settings()
        except Exception as exc:  # noqa: BLE001 - preferences are optional
            ml_env.log(f"cannot load settings: {exc}")
            settings = Settings()
        self._settings = settings

    def _save_preferences(self) -> None:
        """Persist settings, logging failures instead of raising."""

        try:
            save_settings(self._settings)
        except Exception as exc:  # noqa: BLE001 - preferences are optional
            ml_env.log(f"cannot save settings: {exc}")

    def _restore_last_folders(self, initial_folder: Path | None) -> None:
        """Open the previous session's source and destination folders."""

        def usable(value: str | None) -> Path | None:
            # Persisted folders are already absolute and resolved.  Do not
            # expand "~" here: a hand-edited value such as "~nosuchuser/x"
            # makes expanduser() raise before the is_dir() guard can skip it.
            if not value:
                return None
            try:
                path = Path(value)
                return path if path.is_dir() else None
            except (OSError, RuntimeError, ValueError):
                return None

        # Snapshot the destination before loading the source: loading may
        # clear it when the on-screen destination is automatic.
        saved_dest = usable(self._settings.last_dest_folder)
        if initial_folder is not None:
            self.load_folder(initial_folder)
        else:
            saved_source = usable(self._settings.last_source_folder)
            if saved_source is not None:
                self.load_folder(saved_source)

        if self.folder is None or saved_dest is None:
            return

        self._apply_dest_root(saved_dest, from_user=True)

    def _build_ui(self) -> None:
        self.toast_overlay = Adw.ToastOverlay()
        self.set_content(self.toast_overlay)

        toolbar = Adw.ToolbarView()
        self.toast_overlay.set_child(toolbar)

        self.title_widget = Adw.WindowTitle(
            title=APP_DISPLAY_NAME,
            subtitle="Open a folder to get started",
        )
        header = Adw.HeaderBar()
        header.set_title_widget(self.title_widget)

        self.source_toggle = Gtk.ToggleButton()
        self.source_toggle.set_icon_name("sidebar-show-symbolic")
        self.source_toggle.set_active(True)
        self.source_toggle.set_tooltip_text("Toggle source folders")
        self._set_accessible_label(
            self.source_toggle, "Toggle source folders"
        )
        header.pack_start(self.source_toggle)
        toolbar.add_top_bar(header)

        self.split_view = Adw.OverlaySplitView()
        self.split_view.set_sidebar_position(Gtk.PackType.START)
        self.split_view.set_min_sidebar_width(220)
        self.split_view.set_max_sidebar_width(360)
        self.split_view.set_show_sidebar(True)
        toolbar.set_content(self.split_view)

        self._build_clip_dialog()
        self._build_source_tree()
        self.split_view.set_sidebar(self.source_tree)
        self._sidebar_binding = self.source_toggle.bind_property(
            "active",
            self.split_view,
            "show-sidebar",
            GObject.BindingFlags.BIDIRECTIONAL
            | GObject.BindingFlags.SYNC_CREATE,
        )

        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        body.set_hexpand(True)
        body.set_vexpand(True)
        self.split_view.set_content(body)

        self.stack = Gtk.Stack()
        self.stack.set_hexpand(True)
        self.stack.set_vexpand(True)
        self.stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        self.stack.set_transition_duration(120)
        body.append(self.stack)

        self._build_empty_page()
        self._build_viewer_page()
        self.stack.set_visible_child_name("empty")

        self._build_sidebar()
        body.append(self.sidebar)
        self.sidebar.set_visible(False)

        toolbar.add_bottom_bar(self._build_bottom_bar())

        controller = Gtk.EventControllerKey()
        controller.connect("key-pressed", self._on_key_pressed)
        self.add_controller(controller)

        click_controller = Gtk.GestureClick()
        click_controller.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        click_controller.connect("pressed", self._on_window_pressed)
        self.add_controller(click_controller)

    def _build_source_tree(self) -> None:
        self.source_tree = SourceTreePanel(
            on_folder_activated=self._open_source_folder,
            on_browse=self.choose_folder,
            on_error=self._toast,
        )

    def _build_bottom_bar(self) -> Gtk.Box:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        bar.add_css_class("bottom-bar")
        bar.set_halign(Gtk.Align.START)

        self.clip_button = Gtk.Button(icon_name="emblem-system-symbolic")
        self.clip_button.add_css_class("flat")
        self.clip_button.set_tooltip_text("CLIP settings")
        self._set_accessible_label(self.clip_button, "CLIP settings")
        self.clip_button.connect("clicked", self._on_clip_clicked)

        self.rescan_button = Gtk.Button(icon_name="system-search-symbolic")
        self.rescan_button.add_css_class("flat")
        self.rescan_button.set_tooltip_text("Rescan files (Ctrl+R)")
        self._set_accessible_label(
            self.rescan_button, "Rescan files (Ctrl+R)"
        )
        self.rescan_button.connect("clicked", self._on_rescan_clicked)

        bar.append(self.clip_button)
        bar.append(self.rescan_button)
        return bar

    @staticmethod
    def _set_accessible_label(widget: Gtk.Widget, text: str) -> None:
        try:
            widget.update_property(
                [Gtk.AccessibleProperty.LABEL], [text]
            )
        except (AttributeError, TypeError):
            pass

    def _on_rescan_clicked(self, _button: Gtk.Button) -> None:
        self.refresh_files()

    def _open_source_folder(self, folder: Path) -> None:
        """Open a folder picked in the source tree, keeping the current
        position when it is already open."""

        if self.folder is not None and self.images:
            if resolve_path(folder) == resolve_path(self.folder):
                source_tree = getattr(self, "source_tree", None)
                if source_tree is not None:
                    source_tree.reveal(folder)
                return
        self.load_folder(folder)

    def _build_empty_page(self) -> None:
        self.empty_page = Adw.StatusPage(
            icon_name="folder-pictures-symbolic",
            title="Nothing to sort yet",
            description=(
                "Pick a folder in the left source tree, type a path into its "
                "box, or open a folder to preview the images inside."
            ),
        )
        empty_button = Gtk.Button(label="Open Folder…")
        empty_button.add_css_class("pill")
        empty_button.add_css_class("suggested-action")
        empty_button.set_halign(Gtk.Align.CENTER)
        empty_button.connect("clicked", self._on_open_clicked)
        self.empty_page.set_child(empty_button)
        self.stack.add_named(self.empty_page, "empty")

    def _build_viewer_page(self) -> None:
        viewer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        viewer.set_hexpand(True)
        viewer.set_vexpand(True)

        self.image_stack = Gtk.Stack()
        self.image_stack.set_hexpand(True)
        self.image_stack.set_vexpand(True)
        viewer.append(self.image_stack)

        well = Gtk.Box()
        well.add_css_class("image-well")
        well.set_hexpand(True)
        well.set_vexpand(True)

        self.picture = Gtk.Picture()
        self.picture.set_content_fit(Gtk.ContentFit.CONTAIN)
        self.picture.set_can_shrink(True)
        self.picture.set_hexpand(True)
        self.picture.set_vexpand(True)
        well.append(self.picture)
        self.image_stack.add_named(well, "picture")

        self.broken_page = Adw.StatusPage(
            icon_name="image-missing-symbolic",
            title="Can't preview this file",
            description="It may be corrupt or in an unsupported format.",
        )
        self.broken_name = Gtk.Label(wrap=True, justify=Gtk.Justification.CENTER)
        self.broken_name.add_css_class("title-4")
        self.broken_page.set_child(self.broken_name)
        self.image_stack.add_named(self.broken_page, "broken")

        self.image_stack.set_visible_child_name("picture")

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        bar.add_css_class("bottom-bar")

        self.filename_label = Gtk.Label(xalign=0.0)
        self.filename_label.set_hexpand(True)
        self.filename_label.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        self.filename_label.add_css_class("filename")

        self.counter_label = Gtk.Label()
        self.counter_label.add_css_class("counter")
        self.counter_label.set_tooltip_text("Use ← and → to browse")

        self.prev_button = Gtk.Button(icon_name="go-previous-symbolic")
        self.prev_button.set_tooltip_text("Previous image (←)")
        self.prev_button.add_css_class("flat")
        self.prev_button.connect("clicked", lambda _button: self.go(-1))

        self.next_button = Gtk.Button(icon_name="go-next-symbolic")
        self.next_button.set_tooltip_text("Next image (→)")
        self.next_button.add_css_class("flat")
        self.next_button.connect("clicked", lambda _button: self.go(1))

        bar.append(self.filename_label)
        bar.append(self.counter_label)
        bar.append(self.prev_button)
        bar.append(self.next_button)

        viewer.append(bar)
        self.stack.add_named(viewer, "viewer")

    def _install_css(self) -> None:
        provider = Gtk.CssProvider()
        css = Path(__file__).with_name("ui").joinpath("style.css")
        provider.load_from_data(css.read_bytes())
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display,
                provider,
                Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
            )

    def load_folder(self, folder: Path) -> None:
        self._cancel_suggestions()
        folder = folder.expanduser()
        try:
            folder = folder.resolve()
        except (OSError, RuntimeError):
            folder = folder.absolute()

        try:
            images = find_images(folder)
        except OSError as exc:
            self.folder = None
            self.images = []
            self.index = 0
            self.sorted_count = 0
            self.sidebar.set_visible(False)
            self.set_title(APP_DISPLAY_NAME)
            self.title_widget.set_title(APP_DISPLAY_NAME)
            self.title_widget.set_subtitle("Open a folder to get started")
            self.empty_page.set_icon_name("dialog-warning-symbolic")
            self.empty_page.set_title("Can't open that folder")
            self.empty_page.set_description(GLib.markup_escape_text(str(exc)))
            self.stack.set_visible_child_name("empty")
            source_tree = getattr(self, "source_tree", None)
            if source_tree is not None:
                source_tree.set_current_folder(None)
            self._refresh_clip_dialog()
            return

        self.folder = folder
        self.images = images
        self.index = 0
        self.sorted_count = 0

        source_tree = getattr(self, "source_tree", None)
        if source_tree is not None:
            source_tree.set_current_folder(folder)

        name = folder.name or str(folder)
        self.set_title(f"{name} — {APP_DISPLAY_NAME}")
        self.title_widget.set_title(name)
        self.title_widget.set_subtitle(str(folder.parent))

        if self.folder_search.get_text():
            self.folder_search.set_text("")
        self._prepare_dest_root(folder)

        # Persist the pair the user is actually looking at.  An automatic
        # destination is recomputed from the source on the next start, so
        # clear any explicit destination left over from an earlier session.
        if self._dest_root_auto or self.dest_root is None:
            self._settings = replace(
                self._settings,
                last_source_folder=str(folder),
                last_dest_folder=None,
            )
        else:
            self._settings = replace(
                self._settings, last_source_folder=str(folder)
            )
        self._save_preferences()

        if not images:
            self.sidebar.set_visible(False)
            self.empty_page.set_icon_name("folder-pictures-symbolic")
            self.empty_page.set_title("No images in this folder")
            self.empty_page.set_description(
                GLib.markup_escape_text(
                    f"{folder} doesn't contain any supported images."
                )
            )
            self.stack.set_visible_child_name("empty")
            self._refresh_clip_dialog()
            return

        self.sidebar.set_visible(True)
        self.stack.set_visible_child_name("viewer")
        self._show_current()
        self._refresh_clip_dialog()

    def refresh_files(self) -> None:
        """Rescan the source and destination folders without losing place.

        The current image is kept by path when it still exists.  If it was
        moved or deleted outside the app, the nearest remaining image in the
        sorted list is selected instead of jumping back to the first one.
        """

        if self.folder is None:
            self._toast("Open a folder first.")
            return
        if getattr(self, "_clip_maintenance_running", False) or (
            self._clip_destructive_active()
        ):
            self._toast("Wait for CLIP maintenance to finish.")
            return

        old_index = self.index
        current = (
            self.images[old_index] if 0 <= old_index < len(self.images) else None
        )
        try:
            images = find_images(self.folder)
        except OSError as exc:
            self._show_error("Couldn't rescan the folder", str(exc))
            return

        self.images = images
        if not images:
            self.index = 0
            self._refresh_dest_folders()
            self._show_no_images()
            self._refresh_clip_dialog()
            return

        if current is not None:
            try:
                self.index = images.index(current)
            except ValueError:
                self.index = min(old_index, len(images) - 1)
        else:
            self.index = min(max(old_index, 0), len(images) - 1)

        self._refresh_dest_folders()
        self.sidebar.set_visible(True)
        self.stack.set_visible_child_name("viewer")
        self._show_current()
        self._refresh_clip_dialog()

    def _show_no_images(self) -> None:
        self._cancel_suggestions()
        self.sidebar.set_visible(False)
        self.empty_page.set_icon_name("folder-pictures-symbolic")
        self.empty_page.set_title("No images in this folder")
        self.empty_page.set_description(
            GLib.markup_escape_text(
                f"{self.folder} doesn't contain any supported images."
            )
        )
        self.stack.set_visible_child_name("empty")

    def _prepare_dest_root(self, source: Path) -> None:
        """Default the destination to the source's parent until the user
        chooses one explicitly."""

        if self.dest_root is None or self._dest_root_auto:
            self._apply_dest_root(source.parent, from_user=False)
        else:
            self._refresh_dest_folders()

    def _show_current(self) -> None:
        if not self.images:
            return

        path = self.images[self.index]
        total = len(self.images)

        self.filename_label.set_text(path.name)
        self.filename_label.set_tooltip_text(str(path))
        self.counter_label.set_text(f"{self.index + 1} of {total}")
        self.prev_button.set_sensitive(self.index > 0)
        self.next_button.set_sensitive(self.index < total - 1)
        self.skip_button.set_sensitive(total > 1)

        try:
            texture = Gdk.Texture.new_from_filename(str(path))
        except GLib.Error:
            self.picture.set_paintable(None)
            self.broken_name.set_text(path.name)
            self.image_stack.set_visible_child_name("broken")
        else:
            self.picture.set_paintable(texture)
            self.image_stack.set_visible_child_name("picture")

        self._schedule_suggestions()

    def _show_sorted(self) -> None:
        self._cancel_suggestions()
        self.picture.set_paintable(None)
        self.sidebar.set_visible(False)
        count = self.sorted_count
        word = "image" if count == 1 else "images"
        folder_name = self.folder.name if self.folder is not None else "this folder"
        self.empty_page.set_icon_name("object-select-symbolic")
        self.empty_page.set_title("All sorted!")
        self.empty_page.set_description(
            GLib.markup_escape_text(
                f"{count} {word} moved out of {folder_name}."
            )
        )
        self.stack.set_visible_child_name("empty")

    def _show_no_images_left(self) -> None:
        self._cancel_suggestions()
        self.picture.set_paintable(None)
        self.sidebar.set_visible(False)
        folder_name = self.folder.name if self.folder is not None else "this folder"
        self.empty_page.set_icon_name("user-trash-symbolic")
        self.empty_page.set_title("No images left")
        self.empty_page.set_description(
            GLib.markup_escape_text(
                f"There are no images left in {folder_name}."
            )
        )
        self.stack.set_visible_child_name("empty")

    def _on_close_request(self, _window: Adw.ApplicationWindow) -> bool:
        self._closed = True
        self._cancel_suggestion_timer()
        if self._suggestions is not None:
            self._suggestions.close()
        return False

    def _on_destroy(self, _window: Adw.ApplicationWindow) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel_suggestion_timer()
        if self._suggestions is not None:
            self._suggestions.close()

    def show_message(self, message: str) -> None:
        """Show a short message in the main window's toast overlay."""

        self._toast(message, timeout=4)

    def _toast(self, message: str, timeout: int = 2) -> None:
        overlay = self.toast_overlay
        if self._clip_dialog_open():
            overlay = getattr(self, "_clip_toast_overlay", overlay)
        overlay.dismiss_all()
        toast = Adw.Toast(title=message)
        toast.set_timeout(timeout)
        overlay.add_toast(toast)

    def _alert_parent(self):
        return self._clip_dialog if self._clip_dialog_open() else self

    def _show_error(self, heading: str, body: str) -> None:
        dialog = Adw.AlertDialog(heading=heading, body=body)
        dialog.set_property("body-use-markup", False)
        dialog.set_property("heading-use-markup", False)
        dialog.add_response("ok", "OK")
        dialog.set_default_response("ok")
        dialog.set_close_response("ok")
        dialog.present(self._alert_parent())
