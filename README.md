<p align="center">
  <img src="docs/icon.png" width="96" alt="CIS icon">
</p>

<h1 align="center">CLIP Image Sorter (CIS)</h1>


<p align="center">
  A Linux app for sorting images
</p>

<p align="center">
  <img src="docs/screenshot.jpg" alt="CIS sorting a folder of images" width="900">
</p>

## CAUTION
Hello! If you came across this randomly, just a word of caution. This is an extremely vibecoded personal project I worked on. I thought I'd make it public as I couldn't find any other app like this. But expect issues. With that out of the way, I hope you like it!

## Features

- **One image at a time:** click a folder to move the image there and jump to
  the next one. Double click a folder to browse inside it.
- **Smart suggestions (optional):** local [`CLIP AI`](https://huggingface.co/Xenova/clip-vit-base-patch32) suggests the five folders
  that best match the image. Nothing is uploaded.
- **Search or create:** type to find any folder, or press `Enter` to create a
  new one.
- **Skip, Remove, Undo:** leave an image for later, send it to the trash, or
  take back the last move.
- **Safe:** images are only moved, never edited or overwritten — a name clash
  becomes `name (2).jpg`.
  
## Install

You need Linux, Python 3.10+, GTK 4, and libadwaita 1.5+.

| Distribution | Command |
|---|---|
| Arch / Manjaro | `sudo pacman -S --needed python-gobject gtk4 libadwaita` |
| Fedora | `sudo dnf install python3-gobject gtk4 libadwaita` |
| Ubuntu 24.04+ / Debian 13+ | `sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1` |

```bash
git clone https://github.com/KeebleGH/CIS.git
cd CIS
./scripts/install.sh
```

Launch **CIS** from the app menu, or run `cis [folder]`.
To update later: `./scripts/install.sh --update`.

## Enable suggestions

1. Click the gear icon at the bottom-left to open **CLIP settings**.
2. Click **Download CLIP model** (about 89 MB).
3. Suggestions appear as your folders are scanned. **(NOTE: CLIP is very CPU heavy! Expect high usage during scanning!)**

Want CLIP to ignore some folders? Add them under **Folder filters** in the same
dialog.

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Open a folder |
| `Ctrl+L` | Edit the destination path |
| `←` / `→` | Previous / next image |
| `S` | Skip |
| `1`–`5` | Move to suggested folder 1–5 |
| `Ctrl+Z` | Undo |
| `Ctrl+R` | Rescan |

## Uninstall

```bash
./scripts/uninstall.sh
```

Removes the app, model, and caches. **Your images are never touched.**
