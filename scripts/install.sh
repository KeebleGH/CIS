#!/bin/sh
# cis installer
# Install the launcher, desktop entry and icons for the current user.
set -eu

strip_slashes() {
    _value=$1
    while [ "$_value" != "/" ] && [ "${_value%/}" != "$_value" ]; do
        _value=${_value%/}
    done
    printf '%s\n' "$_value"
}

normalize_path() {
    _path=$1
    case $_path in
        "~") _path=$HOME ;;
        "~/"*) _path=$HOME/${_path#\~/} ;;
    esac
    strip_slashes "$_path"
}

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$here/.." && pwd)

HOME=$(strip_slashes "${HOME-}")
bin_dir=$(normalize_path "${XDG_BIN_HOME:-$HOME/.local/bin}")
data_home=$(normalize_path "${XDG_DATA_HOME:-$HOME/.local/share}")
apps_dir=$data_home/applications
icons_root=$data_home/icons/hicolor
icon_id=io.github.KeebleGH.CIS
launcher=$repo/bin/cis
launcher_link=$bin_dir/cis
template=$repo/packaging/cis.desktop.in
desktop_file=$apps_dir/$icon_id.desktop

say() { printf '%s\n' "$*"; }
warn() { printf 'cis: %s\n' "$*" >&2; }
die() { warn "$*"; exit 1; }

read_version() {
    _version=$(sed -n 's/^VERSION = "\([^"]*\)".*/\1/p' \
        "$repo/cis/core.py" 2>/dev/null || true)
    [ -n "$_version" ] || _version=unknown
    printf '%s\n' "$_version"
}

read_commit() {
    if command -v git >/dev/null 2>&1; then
        _tree=$(git -C "$repo" rev-parse --is-inside-work-tree \
            2>/dev/null || true)
        _prefix=$(git -C "$repo" rev-parse --show-prefix \
            2>/dev/null || true)
        if [ "$_tree" = true ] && [ -z "$_prefix" ]; then
            _commit=$(git -C "$repo" rev-parse --short HEAD \
                2>/dev/null || true)
            if [ -n "$_commit" ]; then
                printf '%s\n' "$_commit"
                return 0
            fi
        fi
    fi
    printf 'unknown\n'
}

usage() {
    cat <<'EOF'
Usage: scripts/install.sh [options]

Install the CIS launcher, desktop entry and icons for the current user.

Options:
  --update         pull the latest changes, then reinstall
  -h, --help       show this help
EOF
}

update=0
for arg in "$@"; do
    case $arg in
        --update) update=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            warn "unknown option: $arg"
            usage >&2
            exit 2
            ;;
    esac
done

case $HOME in
    '') die "HOME is not set" ;;
    /*) ;;
    *) die "HOME must be an absolute path: $HOME" ;;
esac

for value in "$bin_dir" "$data_home"; do
    case $value in
        /*) ;;
        *) die "install paths must be absolute: $value" ;;
    esac
done

[ -f "$launcher" ] || die "missing launcher: $launcher"
[ -f "$template" ] || die "missing desktop template: $template"

if [ "$update" = 1 ]; then
    command -v git >/dev/null 2>&1 || \
        die "git is required for --update; install git first"
    work_tree=$(git -C "$repo" rev-parse --is-inside-work-tree \
        2>/dev/null || true)
    [ "$work_tree" = true ] || \
        die "not at the root of a git checkout: $repo; re-clone the repository or download the new release"
    prefix=$(git -C "$repo" rev-parse --show-prefix 2>/dev/null || true)
    [ -z "$prefix" ] || \
        die "not at the root of a git checkout: $repo; re-clone the repository or download the new release"

    old_version=$(read_version)
    old_commit=$(git -C "$repo" rev-parse --short HEAD)
    say "Updating CIS $old_version ($old_commit)…"

    diff_status=0
    git -C "$repo" diff-index --quiet HEAD -- || diff_status=$?
    case $diff_status in
        0) ;;
        1) die "local changes in $repo; commit or stash them before updating" ;;
        *) die "could not inspect the working tree in $repo" ;;
    esac

    branch=$(git -C "$repo" symbolic-ref --quiet --short HEAD 2>/dev/null || true)
    [ -n "$branch" ] || \
        die "cannot update from a detached HEAD; check out a branch first"
    if ! git -C "$repo" config --get "branch.$branch.remote" >/dev/null 2>&1 || \
            ! git -C "$repo" config --get "branch.$branch.merge" \
                >/dev/null 2>&1; then
        die "branch $branch has no upstream; set one with: git branch --set-upstream-to=<remote>/<branch>"
    fi

    git -C "$repo" pull --ff-only || die "git pull --ff-only failed"

    new_version=$(read_version)
    new_commit=$(git -C "$repo" rev-parse --short HEAD)
    say "$old_version ($old_commit) → $new_version ($new_commit)"
fi

say "Installing CIS to $data_home"

mkdir -p -- "$bin_dir" "$apps_dir" \
    "$icons_root/scalable/apps" "$icons_root/symbolic/apps"

# Remove leftovers from Fanart Sorter so only one launcher and menu entry remain.
legacy_launcher=$bin_dir/fanart-sort
if [ -e "$legacy_launcher" ] || [ -L "$legacy_launcher" ]; then
    legacy_ours=0
    if [ -L "$legacy_launcher" ]; then
        legacy_target=$(readlink -- "$legacy_launcher" 2>/dev/null || true)
        # The common leftover points straight at the old checkout's launcher.
        if [ "$legacy_target" = "$repo/bin/fanart-sort" ]; then
            legacy_ours=1
        else
            # A relative target is resolved against the link's directory.
            case $legacy_target in
                /*) ;;
                *) legacy_target=$(dirname -- "$legacy_launcher")/$legacy_target ;;
            esac
            # Accept the target only when [ -f ] finds an existing regular
            # file there (which may follow further symlink hops) carrying
            # both legacy launcher markers.
            if [ -f "$legacy_target" ] && \
                    grep -q 'fanart-sort launcher' "$legacy_target" 2>/dev/null && \
                    grep -q 'python3 -m fanartsort' "$legacy_target" 2>/dev/null; then
                legacy_ours=1
            fi
        fi
    elif [ -f "$legacy_launcher" ] && \
            grep -q 'fanart-sort launcher' "$legacy_launcher" 2>/dev/null && \
            grep -q 'python3 -m fanartsort' "$legacy_launcher" 2>/dev/null; then
        legacy_ours=1
    fi
    if [ "$legacy_ours" = 1 ]; then
        rm -f -- "$legacy_launcher"
    else
        warn "leaving $legacy_launcher in place; it was not installed by this app"
    fi
fi

legacy_icon_id=io.github.fanartsort.FanartSorter
if [ -e "$apps_dir/$legacy_icon_id.desktop" ]; then
    rm -f -- "$apps_dir/$legacy_icon_id.desktop"
fi
if [ -e "$icons_root/scalable/apps/$legacy_icon_id.svg" ]; then
    rm -f -- "$icons_root/scalable/apps/$legacy_icon_id.svg"
fi
if [ -e "$icons_root/symbolic/apps/$legacy_icon_id-symbolic.svg" ]; then
    rm -f -- "$icons_root/symbolic/apps/$legacy_icon_id-symbolic.svg"
fi

# Carry the install metadata over before writing the new file.
legacy_metadata_dir=$data_home/fanart-sort
if [ ! -e "$data_home/cis/installed.json" ] && \
        [ -f "$legacy_metadata_dir/installed.json" ]; then
    if mkdir -p -- "$data_home/cis" && \
            mv -- "$legacy_metadata_dir/installed.json" \
                "$data_home/cis/installed.json"; then
        rmdir -- "$legacy_metadata_dir" 2>/dev/null || true
    else
        warn "could not migrate $legacy_metadata_dir/installed.json"
    fi
fi

# Never silently replace an unrelated command that happens to have our name.
if [ -e "$launcher_link" ] || [ -L "$launcher_link" ]; then
    if [ -L "$launcher_link" ]; then
        current=$(readlink -- "$launcher_link" 2>/dev/null || true)
        case $current in
            "$launcher"|*/bin/cis|bin/cis) : ;;
            *) die "$launcher_link already exists; move it away before installing" ;;
        esac
    elif [ -f "$launcher_link" ] && \
            grep -q 'cis launcher' "$launcher_link" 2>/dev/null && \
            grep -q 'python3 -m cis' "$launcher_link" 2>/dev/null; then
        :
    else
        die "$launcher_link already exists; move it away before installing"
    fi
fi

chmod 0755 -- "$launcher"
ln -sfn -- "$launcher" "$launcher_link"

cp -f -- "$repo/data/icons/hicolor/scalable/apps/$icon_id.svg" \
    "$icons_root/scalable/apps/$icon_id.svg"
cp -f -- "$repo/data/icons/hicolor/symbolic/apps/$icon_id-symbolic.svg" \
    "$icons_root/symbolic/apps/$icon_id-symbolic.svg"
chmod 0644 -- \
    "$icons_root/scalable/apps/$icon_id.svg" \
    "$icons_root/symbolic/apps/$icon_id-symbolic.svg"

# Render the desktop entry, quoting the Exec argument for paths with spaces.
python3 - "$template" "$desktop_file" "$launcher" <<'PY'
import sys
from pathlib import Path

template, target, launcher = sys.argv[1:4]

def quote_exec(value: str) -> str:
    # Quote for the Exec key, then escape every backslash again because the
    # value is also a string in the desktop-entry file format.  Leave % alone:
    # GLib treats the executable as a literal path, so %% would not resolve.
    for char in ("\\", '"', "`", "$"):
        value = value.replace(char, "\\" + char)
    value = value.replace("\\", "\\\\")
    return '"' + value + '"'

text = Path(template).read_text(encoding="utf-8")
Path(target).write_text(
    text.replace("@EXEC@", quote_exec(launcher)), encoding="utf-8"
)
PY
chmod 0644 -- "$desktop_file"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$apps_dir" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1 && \
        [ -f "$icons_root/index.theme" ]; then
    gtk-update-icon-cache -f -t "$icons_root" >/dev/null 2>&1 || true
fi

# Remember what is installed so future tooling can tell when it is stale.
version=$(read_version)
commit=$(read_commit)
metadata_dir=$data_home/cis
metadata_file=$metadata_dir/installed.json
if ! mkdir -p -- "$metadata_dir"; then
    warn "could not create $metadata_dir; skipping install metadata"
elif ! python3 - "$metadata_file" "$version" "$commit" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

target, version, commit = sys.argv[1:4]
data = {
    "version": version,
    "commit": commit,
    "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
try:
    Path(target).write_text(json.dumps(data) + "\n", encoding="utf-8")
except OSError:
    sys.exit(1)
PY
then
    warn "could not write install metadata: $metadata_file"
fi

say "Installed:"
say "  command: $launcher_link"
say "  desktop: $desktop_file"
say "  icons:   $icons_root/{scalable,symbolic}/apps/$icon_id*.svg"

case :${PATH:-}: in
    *:"$bin_dir":*) ;;
    *)
        warn "$bin_dir is not on PATH; add it to run 'cis' from a terminal"
        ;;
esac

say "Launch CIS from the application menu, or run: cis [folder]"
