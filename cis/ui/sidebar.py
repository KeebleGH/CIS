"""Construction of the source and destination sidebar layout."""

from __future__ import annotations


import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gtk

from ..breadcrumb import BreadcrumbBar
from ..dest_tree import DestTreePanel

class _SidebarMixin:
    """Construction of the source and destination sidebar layout."""

    def _build_sidebar(self) -> None:
        self.sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.sidebar.add_css_class("sidebar")
        self.sidebar.set_size_request(340, -1)
        self.sidebar.set_hexpand(False)
        self.sidebar.set_vexpand(True)

        dest_title = Gtk.Label(label="Destination folder", xalign=0.0)
        dest_title.add_css_class("sidebar-title")
        self.sidebar.append(dest_title)

        dest_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)

        self.dest_breadcrumb = BreadcrumbBar(
            on_crumb_activated=self._on_dest_crumb_activated,
            on_submit=self._on_dest_entry_activate,
            placeholder="/path/to/collection",
            edit_tooltip="Edit destination path (Ctrl+L)",
            tooltip="Click a folder to make it the destination",
        )
        self.dest_entry = self.dest_breadcrumb.entry
        self.dest_entry.connect("changed", self._on_dest_entry_changed)

        browse_button = Gtk.Button(icon_name="folder-open-symbolic")
        browse_button.add_css_class("flat")
        browse_button.set_tooltip_text("Choose a destination folder…")
        browse_button.connect("clicked", self._on_dest_browse_clicked)

        dest_row.append(self.dest_breadcrumb)
        dest_row.append(browse_button)
        self.sidebar.append(dest_row)

        self.sidebar.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        self._build_suggestions_section()

        self.sidebar.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

        self.folder_search = Gtk.SearchEntry()
        self.folder_search.set_hexpand(True)
        self.folder_search.set_placeholder_text("Search or create a folder")
        self.folder_search.set_tooltip_text(
            "Filter the destination folders; with no match, Enter creates "
            "the typed folder and moves the current image into it"
        )
        self.folder_search.connect(
            "changed", self._on_folder_search_changed
        )
        self.folder_search.connect(
            "activate", self._on_folder_search_activate
        )
        self.sidebar.append(self.folder_search)

        folders_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        folders_label = Gtk.Label(label="Folders", xalign=0.0)
        folders_label.add_css_class("sidebar-title")
        folders_label.set_hexpand(True)
        self.folders_count = Gtk.Label(xalign=1.0)
        self.folders_count.add_css_class("dim-label")
        folders_header.append(folders_label)
        folders_header.append(self.folders_count)
        self.sidebar.append(folders_header)

        self.folder_stack = Gtk.Stack()
        self.folder_stack.set_hexpand(True)
        self.folder_stack.set_vexpand(True)
        self.folder_stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)

        self.dest_tree = DestTreePanel(
            on_folder_activated=self._move_to,
            on_folder_double_activated=self._on_dest_tree_double_activated,
        )
        self.folder_stack.add_named(self.dest_tree, "tree")

        self.folder_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        self.folder_box.set_valign(Gtk.Align.START)

        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_vexpand(True)
        scrolled.set_child(self.folder_box)
        self.folder_stack.add_named(scrolled, "list")

        self.folder_empty = Gtk.Label(wrap=True, xalign=0.5, yalign=0.0)
        self.folder_empty.add_css_class("dim-label")
        self.folder_stack.add_named(self.folder_empty, "empty")
        self.sidebar.append(self.folder_stack)

        self.skip_button = Gtk.Button()
        self.skip_button.set_child(
            Adw.ButtonContent(
                icon_name="go-next-symbolic",
                label="Skip",
            )
        )
        self.skip_button.set_tooltip_text("Skip this image (S)")
        self.skip_button.connect("clicked", lambda _button: self.skip())
        self.sidebar.append(self.skip_button)

        self.remove_button = Gtk.Button()
        self.remove_button.set_child(
            Adw.ButtonContent(
                icon_name="user-trash-symbolic",
                label="Remove Photo",
            )
        )
        self.remove_button.add_css_class("destructive-action")
        self.remove_button.set_tooltip_text(
            "Move this image to the trash and show the next image"
        )
        self.remove_button.connect(
            "clicked", lambda _button: self.remove_current()
        )
        self.sidebar.append(self.remove_button)

        self.undo_button = Gtk.Button()
        self.undo_button.set_child(
            Adw.ButtonContent(
                icon_name="edit-undo-symbolic",
                label="Undo",
            )
        )
        self.undo_button.set_tooltip_text("Undo the last move (Ctrl+Z)")
        self.undo_button.set_sensitive(False)
        self.undo_button.connect(
            "clicked", lambda _button: self.undo_last()
        )
        self.sidebar.append(self.undo_button)

        hint = Gtk.Label(
            label=(
                "Click a folder to move the current image there; "
                "double-click to sort inside it."
            ),
            xalign=0.0,
            wrap=True,
        )
        hint.add_css_class("caption")
        hint.add_css_class("dim-label")
        self.sidebar.append(hint)

        self._show_dest_tree_or_empty()
