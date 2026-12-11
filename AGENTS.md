# AGENTS.md

**CIS — CLIP Image Sorter** is a Linux desktop app (Python 3.10+, GTK 4,
libadwaita 1.5+) for sorting a folder of unsorted images into category folders.
It shows one image at a time; clicking a folder moves the image there. CLIP is
optional and local: when enabled it suggests the five closest destination
folders. Images are only moved, never edited or overwritten.

The repository is run directly from the checkout. There is no `pyproject.toml`
or package install; `bin/cis` and the launcher put the repo root on
`PYTHONPATH`.

## Working agreement

- Do **not** modify `README.md` without explicit permission from the user.
- `AGENTS.md` is the exception: update it freely whenever the project changes
  so this guide stays accurate.

## Commands

| Task | Command |
|---|---|
| Run | `./bin/cis [folder]` or `python3 -m cis [folder]` |
| All tests | `python3 -m pytest -q` |
| Unittest-only tests | `python3 -m unittest discover -s tests` |
| One test file | `python3 -m pytest tests/test_core.py -q` |
| Install / update | `./scripts/install.sh` / `./scripts/install.sh --update` |
| Uninstall | `./scripts/uninstall.sh` |
| Create private ML venv | `python3 -m cis.model_cli setup` |
| Model status / doctor | `python3 -m cis.model_cli list` / `doctor` |
| Download / verify model | `python3 -m cis.model_cli download clip-vit-b32` / `verify` |
| Rank folders for an image | `python3 -m cis.model_cli recommend IMAGE --root COLLECTION` |

Current baseline (Python 3.13, GTK available): **688 passed, 2 skipped**.
`unittest discover` runs 661 tests; the difference is the pytest-only installer
tests. Window tests skip cleanly when GTK/libadwaita is unavailable.

## Where things are

| Path | What lives there |
|---|---|
| `bin/cis` | Shell launcher: resolves symlinks, sets `PYTHONPATH`, execs `python3 -m cis`. |
| `cis/app.py` | `Adw.Application` entry point: migration, optional folder argument, re-exec into the ML venv, bootstrap vs. main window. |
| `cis/bootstrap_window.py` | First-run dialog that installs numpy/Pillow/onnxruntime in a worker and restarts. |
| `cis/window.py` | `MainWindow`: shared state, layout, `load_folder`, `refresh_files`, image display, toasts. |
| `cis/ui/input.py` | Keyboard shortcuts and text-focus guards. |
| `cis/ui/sorting.py` | Move, skip, trash, undo, folder chooser, prev/next. |
| `cis/ui/destination.py` | Destination root, folder refresh, search/create, row wiring. |
| `cis/ui/suggestion_panel.py` | Suggested-folders UI, debounce, worker-update marshalling, stale-update rejection. |
| `cis/ui/clip_dialog.py` | CLIP settings dialog: model, cache, rescan, folder-filters entry. |
| `cis/ui/clip_filters.py` | Destination exclusion/inclusion rules and cache purging. |
| `cis/ui/clip_maintenance.py` | Destructive cache/model operations on a worker thread. |
| `cis/ui/sidebar.py` | Builds the right sidebar (destination, suggestions, search, actions). |
| `cis/ui/style.css` | Application CSS. |
| `cis/core.py` | GTK-free domain core: image discovery, natural ordering, path safety, folder creation, moves, undo. |
| `cis/preferences.py` | Forgiving JSON settings store (`~/.config/cis/settings.json`). |
| `cis/migrate.py` | One-time migration from old Fanart Sorter paths. |
| `cis/folder_tree.py` | Shared lazy folder-tree model, filtering, sorting, expansion restore. |
| `cis/source_tree.py` | Source tree rooted at Home, path entry, reveal current folder. |
| `cis/dest_tree.py` | Destination tree; hides the source folder and blocks symlink loops. |
| `cis/breadcrumb.py` | Clickable path bar with overflow menu and edit mode. |
| `cis/click_dispatch.py` | Holds first clicks so single = move, double = re-root. |
| `cis/model_catalog.py` | Pinned model metadata: CLIP ViT-B/32 int8, sizes, SHA-256. |
| `cis/model_store.py` | Model download/resume/verify/remove under `~/.cache/cis/models`. |
| `cis/inference.py` | CLIP preprocessing and ONNX inference; heavy imports are lazy. |
| `cis/embedding_cache.py` | Disk cache of embeddings keyed by model id + resolved image path. |
| `cis/similarity.py` | Ranking: mean of the top-N cosine similarities per folder. |
| `cis/scanning.py` | Background scan worker and snapshot publisher. |
| `cis/suggestions.py` | `SuggestionController`: model loading, downloads, scans, immutable updates. |
| `cis/ml_env/` | Private venv paths, probing, installer, re-exec (`paths.py`, `status.py`, `_install.py`, `restart.py`). |
| `cis/model_cli.py` | CLI: `list`, `doctor`, `setup`, `download`, `verify`, `remove`, `dir`, `recommend`, `embed`, `similar`. |
| `scripts/install.sh`, `scripts/uninstall.sh` | Launcher/desktop/icons/metadata and cleanup. |
| `packaging/cis.desktop.in`, `data/icons/` | Desktop entry template and app icons. |
| `requirements-ml.txt` | Optional ML dependencies: numpy, Pillow, onnxruntime. |
| `tests/` | `unittest` suites plus `test_install_script.py` (pytest); `window_helpers.py` is the shared GTK/fake hub. |
| `README.md` | Short user guide: features, install, update, enabling CLIP, shortcuts, uninstall. Keep it concise. |

## Runtime flows

**Startup**
1. `cis.app.main()` runs `migrate.migrate_legacy_paths()`.
2. Parses the first non-option argument as an initial folder.
3. `ml_env.reexec_if_ready("cis", args)` may `os.execve` into the private venv.
4. `do_activate` opens `MainWindow` if the runtime is ready; otherwise it opens
   `BootstrapWindow` (when auto-install is enabled) or the main window with a
   setup hint. Manual sorting always works.

**Sorting**
1. `MainWindow.load_folder()` calls `core.find_images()` and resets state.
2. Destination defaults to `source.parent` while `_dest_root_auto` is true.
3. `_show_current()` renders the image and schedules suggestions.
4. A row click is held by `HeldClickDispatcher`; after the double-click window
   `_move_to()` runs.
5. `_move_to()` calls `core.move_image()` (unique name, never overwrite),
   relocates the cached embedding, pushes a `MoveRecord`, and advances.
6. Skip wraps; Remove uses `Gio.File.trash`; Undo calls `core.undo_move`.
7. `refresh_files()` keeps the current image by path when it still exists.

**Suggestions**
1. `_schedule_suggestions()` debounces 150 ms, then asks
   `SuggestionController.request_scan()` with the current image, the next two
   source images, destination folders, and filter lists.
2. The controller lazily loads the embedder/cache and starts `ScanEngine`.
3. `_ScanJob` embeds the query, warms upcoming images, scans destination leaf
   folders, embeds in batches of 3, and publishes partial `ScanSnapshot`s.
4. `rank_folders()` returns up to five folders.
5. The controller emits `SuggestionUpdate` with a monotonic `sequence`.
6. The UI marshals it with `GLib.idle_add`, rejects stale updates, validates
   the folders, and renders at most five rows.

**Models and maintenance**
- Downloads are pinned to a Hugging Face revision and verified by SHA-256;
  interrupted files keep a `.part` and resume.
- Cache/model deletion and filter changes run off the GTK thread and return
  through `GLib.idle_add`.
- When filters block more destinations, blocked embeddings are purged and a
  rescan runs.

## Data and environment

| Data | Default | Override |
|---|---|---|
| Settings | `~/.config/cis/settings.json` | `XDG_CONFIG_HOME` |
| Private venv | `~/.local/share/cis/ml-venv` | `CIS_ML_ENV` |
| Install metadata | `~/.local/share/cis/installed.json` | `XDG_DATA_HOME` |
| Launcher | `~/.local/bin/cis` | `XDG_BIN_HOME` |
| Models | `~/.cache/cis/models/<model-id>/` | `CIS_MODEL_DIR` |
| Embeddings | `~/.cache/cis/embeddings/` | `CIS_EMBEDDING_DIR` |
| Bootstrap log | `~/.cache/cis/bootstrap.log` | `XDG_CACHE_HOME` |

Settings keys: `clip_include_folders`, `clip_exclude_folders`,
`last_source_folder`, `last_dest_folder`. Loading ignores bad/unknown keys;
saving is atomic.

Other env vars: `CIS_ML_AUTO_INSTALL` (disable with `0`/`false`/`no`/`off`),
`CIS_ML_REEXEC` (set by the re-exec), and legacy `FANART_SORT_*` equivalents.
Legacy Fanart Sorter settings, cache, venv, and install metadata are migrated
automatically; existing CIS data is never overwritten.

## Invariants and traps

- **Never overwrite or edit user images.** Always use
  `core.unique_destination()` / `move_image()` / `undo_move()`. Clashes become
  `name (2).jpg`.
- **The source folder is excluded** from the destination tree, search,
  suggestions, and its own ancestors/subtree. The destination root itself is
  never a suggestion.
- **Destination defaults to the source parent** while automatic. A user-chosen
  destination is pinned and persisted.
- **A single click must wait** for the double-click window. Do not call
  `_move_to()` directly from a pointer handler; `HeldClickDispatcher` owns this.
- **Never touch GTK from a worker thread.** Suggestion callbacks run off-thread;
  marshal with `GLib.idle_add`. `ScanEngine._publish` intentionally calls user
  code without holding its lock.
- **Discard stale suggestion updates** using `SuggestionUpdate.sequence` and
  `_suggestion_min_sequence`; the query must still match the current image.
- **Keep the ML stack optional.** Do not import numpy/Pillow/onnxruntime at
  module import time outside `inference.py`/`scanning.py`/`similarity.py`
  (which are loaded lazily by `suggestions.py`). Missing deps must show a setup
  hint, not a traceback.
- **Use `resolve_path()` / `is_within()`** for comparisons. Do not compare raw
  paths when symlinks or `..` are possible. Hidden files/directories are ignored.
- **Folder filters are destination-only.** The source image is always embedded.
  An inclusion re-enables a subtree under an exclusion. When the blocked set
  grows, purge newly blocked embeddings and rescan.
- **Preferences and migration must fail soft.** A corrupt or missing file falls
  back to defaults; migration never overwrites existing CIS data.
- `APP_ID = "io.github.KeebleGH.CIS"` is used by GTK, the desktop file, and the
  icons. `VERSION` is a literal `VERSION = "..."` line in `cis/core.py`; the
  installer parses that exact form.
- The launcher shows `Name=CLIP Image Sorter (CIS)` with the subtext
  `GenericName=Image sorting via CLIP` from `packaging/cis.desktop.in`.
  The app icon is a raster embedded in the scalable SVG; `docs/icon.png` is
  a 240 px render of it for the README.

## Testing

- Use `unittest` style except `tests/test_install_script.py`, which is pytest.
- Run from the repo root; `tests/` is not a package and `window_helpers` relies
  on the tests directory being on `sys.path`.
- Window tests must import GTK under `try/except` and skip when unavailable,
  following `tests/window_helpers.py` and `@unittest.skipIf(MainWindow is None,
  ...)`.
- No network and no display. Inject `urlopen` for model/installer tests, fake
  embedders for inference/scanning, and use temporary directories.
- Installer tests isolate the real user environment with temporary `HOME`,
  `XDG_*`, and `GIT_*` variables.

## Common changes

| Task | Files |
|---|---|
| Add a shortcut | `cis/ui/input.py`, README shortcut table |
| Change move/undo/name clashes | `cis/core.py` |
| Change destination/search | `cis/ui/destination.py`, `cis/dest_tree.py` |
| Change suggestion scheduling/rendering | `cis/ui/suggestion_panel.py` |
| Change scan batching/order | `cis/scanning.py` |
| Change folder ranking | `cis/similarity.py` |
| Change embedding cache | `cis/embedding_cache.py` |
| Change model download/verify | `cis/model_store.py`, `cis/model_catalog.py` |
| Change folder filters | `cis/ui/clip_filters.py`, `cis/preferences.py` |
| Change venv/probe/re-exec | `cis/ml_env/*` |
| Change installer/uninstaller | `scripts/install.sh`, `scripts/uninstall.sh` |
| Change user-visible text | relevant `cis/ui/*` and `README.md` |

## Style

- Python 3.10+, `from __future__ import annotations`, typed public functions.
- Four spaces, ~79 columns, module/function docstrings. Existing comments
  explain *why* (GTK quirks, races, symlinks); preserve that style.
- Frozen/slots dataclasses for immutable value objects.
- Keep `core.py`, `preferences.py`, `model_catalog.py`, and `migrate.py`
  third-party-free and headless-testable.
- User-facing failures become toasts/dialogs or `SuggestionUpdate.errors`, not
  tracebacks. Log background failures with `ml_env.log`.
- Do not add a build system or new system dependencies unless explicitly asked.
  New ML deps go in `requirements-ml.txt` and `cis/ml_env/paths.py`.
- Leave `README.md` alone unless the user explicitly asks for it. Keep
  `AGENTS.md` current as part of normal work.
