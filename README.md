<p align="center">
  <img src="docs/icon.png" width="96" alt="CIS icon">
</p>

<h1 align="center">CIS</h1>

<p align="center">CLIP Image Sorter</p>

<p align="center">
  <strong>One image. One click. The right character folder.</strong><br>
  A small GTK4 app for sorting a folder of unsorted images.
</p>

<p align="center">
  <img src="docs/screenshot.jpg" alt="CIS sorting a folder of images" width="900">
</p>

## What it does

Open the folder full of unsorted images. CIS shows them one at a
time and provides a tree of the character folders in your collection. Use a
folder's chevron to expand or collapse it; single click a folder to move the
image there and advance to the next one, or double click it to sort inside it.

- **Source folder tree:** a collapsible panel on the left shows the folders in
  your Home directory; click a folder to sort the images directly inside it.
  The breadcrumb bar above it opens any ancestor as the source folder.
- **Destination folder tree:** the right sidebar shows the folders inside your
  destination. Use the chevron to expand or collapse a folder; single click a
  folder to move the current image into it. The send waits out the
  double-click window, so a double click is never misread as a move: double
  click a folder instead to make it the new destination, or press `Enter` on a
  focused folder. The breadcrumb bar above it re-roots the destination when you
  click an ancestor folder.
- **Path bars:** folder paths show as clickable breadcrumbs with `/`
  separators; hover a segment to highlight it. When the path is too long for
  the bar, leading folders collapse into a `...` button that lists every hidden
  ancestor. The pencil button swaps the crumbs for a text entry: type an
  absolute path, a `~` path, or a path relative to Home, then press `Enter` to
  apply it or `Escape` to cancel. The folder button beside each bar opens the
  file chooser.
- **Suggested folders:** with CLIP enabled, the five closest folders inside your destination folder appear at the top, including nested subfolders. Single click a folder to move the current image into it after the double-click window; double click it to make it the new destination.
- **Search or create:** type to filter destination folders, including nested subfolders; single click a result to move the image there after the double-click window, double click it to make it the new destination, or press `Enter` to move to a unique match or create the typed folder.
- **Skip:** leave an image for later.
- **Remove Photo:** send it to the system trash.
- **Undo:** take back the last move from the right sidebar.
- Existing files are never overwritten; a clash becomes `name (2).jpg`.

Your folder names are the categories:

```text
haikyuu/
├── Unsorted/              ← open this folder
├── Hinata Shoyo/          ← click to move the image here
├── Tobio Kageyama/
└── Karasuno/
```

The destination defaults to the source folder's parent, and the source folder is
hidden from the tree and search results. The app only moves images; it never
edits them.

The left **Source folders** panel is shown by default; toggle it with the button
at the left of the header. It lists the folders inside your Home directory,
expanding as you browse. The dim caption explains when the current folder lives
outside Home. The gear button at the bottom-left opens **CLIP settings**, and
the magnifying-glass button rescans the source folder (`Ctrl+R`).

## Install

You need Linux, Python 3.10+, GTK 4, and libadwaita 1.5 or newer.

| Distribution | Command |
|---|---|
| Arch / Manjaro | `sudo pacman -S --needed python-gobject gtk4 libadwaita` |
| Fedora | `sudo dnf install python3-gobject gtk4 libadwaita` |
| Ubuntu 24.04+ / Debian 13+ | `sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1` |

Clone the repository, then install it for your user:

```bash
git clone https://github.com/KeebleGH/Fanart-sorter.git
cd Fanart-sorter
./scripts/install.sh
```

Launch **CIS** from the application menu, or run:

```bash
cis
cis ~/Pictures/haikyuu/Unsorted
```

The installer needs no root. On first launch, the app may install `numpy`,
`Pillow`, and `onnxruntime` into a private environment (about 100–150 MB).
You can skip that and still sort manually.

## Update

From your clone:

```bash
./scripts/install.sh --update
```

It pulls with `--ff-only`, refuses if you have tracked local changes (untracked
files are fine), then refreshes the launcher, icons, and menu entry. It requires
a git clone checked out on a branch with an upstream; a pull can still abort if
an incoming file would overwrite an untracked one. (`git pull &&
./scripts/install.sh` also works.)

## Migrating from Fanart Sorter

CIS keeps your existing data. On first launch it moves the old settings
(`~/.config/fanart-sort/settings.json`), CLIP model files, embedding cache and
private ML environment (`~/.local/share/fanart-sort/ml-venv`) to the new
`~/.config/cis`, `~/.cache/cis` and `~/.local/share/cis` locations. Existing
CIS files are never overwritten; anything that cannot be moved is left where it
was.

The installer removes the old launcher, application-menu entry and icons, and
carries the install metadata over to `~/.local/share/cis/installed.json`.
Uninstalling CIS cleans up both the old and the new locations. A moved
environment's console scripts (for example `bin/pip`) still point at the old
location, so run `python -m pip` inside the environment instead.

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Open a folder |
| `Ctrl+L` | Edit the destination path |
| `←` / `→` | Previous / next image |
| `S` | Skip the current image |
| `1`–`5` | Move to suggested folder 1–5 |
| `Ctrl+Z` | Undo the last move |
| `Ctrl+R` | Rescan files and suggestions |
| `Enter` | Apply destination path, or move/create from folder search (nested subfolders included) |

## What CLIP does

CLIP is optional. It compares the current image with the images already in your
destination folders and puts the **five closest folders** at the top of the
sidebar. Everything runs locally — images are never uploaded.

Each folder is scored by the average cosine similarity of its 10 closest
images. A folder with several consistent images gives better suggestions than
one with a couple of random pictures. Manual sorting works without CLIP.

Every folder inside the destination tree that directly contains images becomes
its own candidate at any depth, so suggestions work across nested collections
such as `gachiakuta/Tamsy`. Folders outside the destination tree are never
suggested, even when their images are already in the embedding cache. Nested
suggestions show a dim parent path, and clicking one moves the image into that
exact folder.

The **Folder filters** page of the CLIP dialog controls destination folders
only. It lists excluded destination folders; each one can get exceptions with
**+ Except**, and those exceptions appear indented under their parent. Excluded
destination folders and their subtrees are skipped by CLIP scanning and
suggestions, and manual moves into a blocked destination do not relocate an
embedding there. An exception re-enables that subfolder and its subtree, so
excluding `/photos` while excepting `/photos/good` scans only the good
destination subfolder. Excluding a folder with an equal exception consumes that
exception; an ancestor exception still overrides the new exclusion for its
subtree. Re-excluding an already excluded folder removes any leftover equal
exception. Removing an excluded folder also removes every exception inside it,
including one shown under a more specific nested exclusion. The source image
(and the next images prepared for suggestions) is always embedded: filters never
apply to the source side. When a change blocks more destinations, CLIP deletes
the newly blocked cached embeddings and rescans automatically, and the
exclusions and exceptions persist between runs.

To enable it:

1. Click the gear icon at the bottom-left to open **CLIP settings**.
2. Under **Model settings**, click **Download CLIP model** (about 89 MB).
3. Wait for the download; suggestions appear as the scan runs.

The **CLIP** dialog can also rescan files, delete and rebuild the embedding
cache, verify or remove the model, and open the model/cache folders. Embeddings
are cached in `~/.cache/cis/embeddings`, so later scans are faster.

## Uninstall

From the checkout:

```bash
./scripts/uninstall.sh
```

It removes the launcher, application-menu entry, icons, private ML environment,
CLIP model, and caches. **Your images and folders are never touched.**

Useful options:

```bash
./scripts/uninstall.sh --dry-run     # preview
./scripts/uninstall.sh --yes         # no confirmation
./scripts/uninstall.sh --keep-models # keep the CLIP weights
```
