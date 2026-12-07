#!/bin/sh
# fanart-sort installer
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
icon_id=io.github.fanartsort.FanartSorter
launcher=$repo/bin/fanart-sort
launcher_link=$bin_dir/fanart-sort
template=$repo/packaging/fanart-sort.desktop.in
desktop_file=$apps_dir/$icon_id.desktop

say() { printf '%s\n' "$*"; }
warn() { printf 'fanart-sort: %s\n' "$*" >&2; }
die() { warn "$*"; exit 1; }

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

say "Installing Fanart Sorter to $data_home"

mkdir -p -- "$bin_dir" "$apps_dir" \
    "$icons_root/scalable/apps" "$icons_root/symbolic/apps"

# Never silently replace an unrelated command that happens to have our name.
if [ -e "$launcher_link" ] || [ -L "$launcher_link" ]; then
    if [ -L "$launcher_link" ]; then
        current=$(readlink -- "$launcher_link" 2>/dev/null || true)
        case $current in
            "$launcher"|*/bin/fanart-sort|bin/fanart-sort) : ;;
            *) die "$launcher_link already exists; move it away before installing" ;;
        esac
    elif [ -f "$launcher_link" ] && \
            grep -q 'fanart-sort launcher' "$launcher_link" 2>/dev/null && \
            grep -q 'python3 -m fanartsort' "$launcher_link" 2>/dev/null; then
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

say "Installed:"
say "  command: $launcher_link"
say "  desktop: $desktop_file"
say "  icons:   $icons_root/{scalable,symbolic}/apps/$icon_id*.svg"

case :${PATH:-}: in
    *:"$bin_dir":*) ;;
    *)
        warn "$bin_dir is not on PATH; add it to run 'fanart-sort' from a terminal"
        ;;
esac

say "Launch Fanart Sorter from the application menu, or run: fanart-sort [folder]"
