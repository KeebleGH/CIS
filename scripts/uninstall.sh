#!/bin/sh
# cis uninstaller
# Remove the launcher and, by default, everything the app created.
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
cache_home=$(normalize_path "${XDG_CACHE_HOME:-$HOME/.cache}")
apps_dir=$data_home/applications
icons_root=$data_home/icons/hicolor
icon_id=io.github.KeebleGH.CIS
launcher=$bin_dir/cis
desktop_file=$apps_dir/$icon_id.desktop

venv=$(normalize_path "${CIS_ML_ENV:-${FANART_SORT_ML_ENV:-$data_home/cis/ml-venv}}")
cache=$(normalize_path "$cache_home/cis")
models=$(normalize_path "${CIS_MODEL_DIR:-${FANART_SORT_MODEL_DIR:-$cache/models}}")
embeddings=$(normalize_path \
    "${CIS_EMBEDDING_DIR:-${FANART_SORT_EMBEDDING_DIR:-$cache/embeddings}}")
legacy_venv=$(normalize_path "$data_home/fanart-sort/ml-venv")
legacy_cache=$(normalize_path "$cache_home/fanart-sort")
legacy_models=$(normalize_path "$legacy_cache/models")

yes=0
dry_run=0
keep_models=0
keep_cache=0
keep_venv=0
force=0
unsafe=0

usage() {
    cat <<'EOF'
Usage: scripts/uninstall.sh [options]

Remove the CIS launcher and, by default, everything the app created:
the private ML venv, CLIP model weights, embedding cache and bootstrap cache.

Options:
  -y, --yes        do not ask for confirmation
  --dry-run        show what would be removed, change nothing
  --keep-models    keep downloaded CLIP model weights
  --keep-cache     keep the model, embedding and bootstrap caches
  --keep-venv      keep the private ML virtual environment
  --force          run even if CIS appears to be running
  -h, --help       show this help
EOF
}

for arg in "$@"; do
    case $arg in
        -y|--yes) yes=1 ;;
        --dry-run) dry_run=1 ;;
        --keep-models) keep_models=1 ;;
        --keep-cache) keep_cache=1 ;;
        --keep-venv) keep_venv=1 ;;
        --force) force=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            printf 'cis: unknown option: %s\n' "$arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

say() { printf '%s\n' "$*"; }
warn() { printf 'cis: %s\n' "$*" >&2; }

case $HOME in
    '') warn "HOME is not set"; exit 1 ;;
    /*) ;;
    *) warn "HOME must be an absolute path: $HOME"; exit 1 ;;
esac

if [ "$force" = 0 ] && command -v pgrep >/dev/null 2>&1; then
    if pgrep -u "$(id -u)" -f 'python[0-9.]* -m cis' \
            >/dev/null 2>&1; then
        warn "CIS appears to be running; close it first (or use --force)."
        exit 1
    fi
fi

plan=$(mktemp "${TMPDIR:-/tmp}/cis-uninstall.XXXXXX")
trap 'rm -f -- "$plan" "$plan.sorted"' EXIT

size_of() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        du -sh -- "$1" 2>/dev/null | cut -f1
    else
        printf 'missing'
    fi
}

# True when $1 is $2 or lives inside $2.
path_within() {
    case $1 in
        "$2"|"$2"/*) return 0 ;;
    esac
    return 1
}

safe_remove_target() {
    _target=$1
    case $_target in
        ''|'/'|"$HOME") return 1 ;;
        /*) ;;
        *) return 1 ;;
    esac
    # Reject non-canonical forms such as $HOME/, /tmp//x or /tmp/../x.
    case $_target/ in
        *'/../'*|*'/./'*|*'//'*) return 1 ;;
    esac
    # Refuse system directories and any directory the installer writes into
    # (or one of their parents) even if an override points at them.
    case $_target in
        /bin|/boot|/dev|/etc|/home|/lib|/lib64|/media|/mnt|/opt|/proc)
            return 1 ;;
        /root|/run|/sbin|/srv|/sys|/tmp|/usr|/var)
            return 1 ;;
    esac
    for _protected in "$HOME" "$data_home" "$cache_home" "$bin_dir" \
            "$apps_dir" "$icons_root" "$repo"; do
        if path_within "$_protected" "$_target"; then
            return 1
        fi
    done
    return 0
}

target_is_kept() {
    _target=$1
    if [ "$keep_cache" = 1 ]; then
        if path_within "$_target" "$cache" || path_within "$cache" "$_target"; then
            return 0
        fi
        if path_within "$_target" "$legacy_cache" || \
                path_within "$legacy_cache" "$_target"; then
            return 0
        fi
    fi
    if [ "$keep_models" = 1 ]; then
        if path_within "$_target" "$models" || \
                path_within "$models" "$_target"; then
            return 0
        fi
        if path_within "$_target" "$legacy_models" || \
                path_within "$legacy_models" "$_target"; then
            return 0
        fi
    fi
    if [ "$keep_venv" = 1 ]; then
        if path_within "$_target" "$venv" || path_within "$venv" "$_target"; then
            return 0
        fi
        if path_within "$_target" "$legacy_venv" || \
                path_within "$legacy_venv" "$_target"; then
            return 0
        fi
    fi
    return 1
}

add_target() {
    label=$1
    path=$2
    [ -n "$path" ] || return 0
    if [ ! -e "$path" ] && [ ! -L "$path" ]; then
        return 0
    fi
    if target_is_kept "$path"; then
        return 0
    fi
    if ! safe_remove_target "$path"; then
        warn "refusing to remove unsafe path: $path"
        unsafe=1
        return 0
    fi
    # Do not list a path that is already covered by a parent target.
    if [ -s "$plan" ]; then
        while IFS='	' read -r _ existing; do
            if path_within "$path" "$existing"; then
                return 0
            fi
        done < "$plan"
    fi
    printf '%s\t%s\n' "$label" "$path" >> "$plan"
}

add_cache_targets() {
    _cache_dir=$1
    if [ ! -d "$_cache_dir" ] || [ -L "$_cache_dir" ]; then
        add_target "cache" "$_cache_dir"
        return 0
    fi
    _found=0
    for entry in "$_cache_dir"/* "$_cache_dir"/.[!.]* "$_cache_dir"/..?*; do
        [ -e "$entry" ] || [ -L "$entry" ] || continue
        _found=1
        add_target "cache" "$entry"
    done
    if [ "$_found" = 0 ]; then
        add_target "cache" "$_cache_dir"
    fi
}

# Drop exact duplicates and paths that are already covered by a parent target.
normalize_plan() {
    [ -s "$plan" ] || return 0
    awk -F '\t' '
        {
            label[NR] = $1
            path[NR] = $2
            count = NR
        }
        END {
            for (i = 1; i <= count; i++) {
                drop = 0
                for (j = 1; j <= count; j++) {
                    if (i == j)
                        continue
                    if (path[i] == path[j]) {
                        if (j < i) {
                            drop = 1
                            break
                        }
                    } else if (index(path[i], path[j] "/") == 1) {
                        drop = 1
                        break
                    }
                }
                if (!drop)
                    printf "%s\t%s\n", label[i], path[i]
            }
        }' "$plan" > "$plan.sorted"
    mv -f -- "$plan.sorted" "$plan"
}

resolve_link() {
    _link=$1
    _count=0
    while [ -L "$_link" ]; do
        _count=$((_count + 1))
        if [ "$_count" -gt 40 ]; then
            return 1
        fi
        _dir=$(CDPATH= cd -- "$(dirname -- "$_link")" && pwd) || return 1
        _dest=$(readlink -- "$_link") || return 1
        case $_dest in
            /*) _link=$_dest ;;
            *) _link=$_dir/$_dest ;;
        esac
    done
    printf '%s\n' "$_link"
}

launcher_is_ours() {
    [ -e "$launcher" ] || [ -L "$launcher" ] || return 1
    if [ -L "$launcher" ]; then
        raw=$(readlink -- "$launcher" 2>/dev/null || true)
        case $raw in
            */bin/cis|bin/cis) return 0 ;;
        esac
        target=$(resolve_link "$launcher") || return 1
    else
        target=$launcher
    fi
    [ -f "$target" ] || return 1
    grep -q 'cis launcher' "$target" 2>/dev/null || return 1
    grep -q 'python3 -m cis' "$target" 2>/dev/null
}

legacy_launcher_is_ours() {
    [ -e "$legacy_launcher" ] || [ -L "$legacy_launcher" ] || return 1
    if [ -L "$legacy_launcher" ]; then
        raw=$(readlink -- "$legacy_launcher" 2>/dev/null || true)
        case $raw in
            */bin/fanart-sort|bin/fanart-sort) return 0 ;;
        esac
        target=$(resolve_link "$legacy_launcher") || return 1
    else
        target=$legacy_launcher
    fi
    [ -f "$target" ] || return 1
    grep -q 'fanart-sort launcher' "$target" 2>/dev/null || return 1
    grep -q 'python3 -m fanartsort' "$target" 2>/dev/null
}

legacy_launcher=$bin_dir/fanart-sort

if launcher_is_ours; then
    add_target "launcher" "$launcher"
fi

legacy_icon_id=io.github.fanartsort.FanartSorter
legacy_desktop_file=$apps_dir/$legacy_icon_id.desktop
if legacy_launcher_is_ours; then
    add_target "launcher" "$legacy_launcher"
fi
add_target "desktop" "$legacy_desktop_file"
add_target "icon" "$icons_root/scalable/apps/$legacy_icon_id.svg"
add_target "icon" "$icons_root/symbolic/apps/$legacy_icon_id-symbolic.svg"
add_target "metadata" "$data_home/fanart-sort/installed.json"

add_target "desktop" "$desktop_file"
add_target "icon" "$icons_root/scalable/apps/$icon_id.svg"
add_target "icon" "$icons_root/symbolic/apps/$icon_id-symbolic.svg"
add_target "metadata" "$data_home/cis/installed.json"

if [ "$keep_venv" = 0 ]; then
    add_target "ml-venv" "$venv"
    add_target "ml-venv" "$legacy_venv"
fi

if [ "$keep_cache" = 0 ]; then
    add_cache_targets "$cache"
    add_cache_targets "$legacy_cache"
    # Catch model and embedding stores that live outside the cache; targets
    # inside the cache are already covered above.
    case $models in
        "$cache"|"$cache"/*) ;;
        *) add_target "models" "$models" ;;
    esac
    case $embeddings in
        "$cache"|"$cache"/*) ;;
        *) add_target "embeddings" "$embeddings" ;;
    esac
fi

normalize_plan

if [ ! -s "$plan" ]; then
    if [ "$unsafe" = 1 ]; then
        warn "nothing safe to remove"
        exit 1
    fi
    say "Nothing to remove."
    exit 0
fi

say "The following will be removed:"
while IFS='	' read -r label path; do
    printf '  %-12s %s (%s)\n' "$label" "$path" "$(size_of "$path")"
done < "$plan"

if [ "$dry_run" = 1 ]; then
    if [ "$unsafe" = 1 ]; then
        exit 1
    fi
    exit 0
fi

if [ "$yes" = 0 ]; then
    printf 'Remove these? [y/N] '
    answer=
    read -r answer || true
    case $answer in
        [yY]|[yY][eE][sS]) ;;
        *)
            say "Cancelled."
            exit 1
            ;;
    esac
fi

remove_path() {
    if ! safe_remove_target "$1"; then
        warn "refusing to remove unsafe path: $1"
        return 1
    fi
    rm -rf -- "$1"
    say "removed $1"
}

failed=0
while IFS='	' read -r label path; do
    remove_path "$path" || failed=1
done < "$plan"

# Drop parents that are now empty, without touching anything else.
if [ "$keep_cache" = 0 ] && safe_remove_target "$cache"; then
    rmdir -- "$cache" 2>/dev/null || true
fi
if safe_remove_target "$data_home/fanart-sort"; then
    rmdir -- "$data_home/fanart-sort" 2>/dev/null || true
fi
if safe_remove_target "$data_home/cis"; then
    rmdir -- "$data_home/cis" 2>/dev/null || true
fi
if safe_remove_target "$cache_home/cis"; then
    rmdir -- "$cache_home/cis" 2>/dev/null || true
fi
if [ "$keep_cache" = 0 ] && safe_remove_target "$legacy_cache"; then
    rmdir -- "$legacy_cache" 2>/dev/null || true
fi

case $apps_dir in
    /*)
        if command -v update-desktop-database >/dev/null 2>&1; then
            update-desktop-database "$apps_dir" >/dev/null 2>&1 || true
        fi
        ;;
esac
case $icons_root in
    /*)
        if command -v gtk-update-icon-cache >/dev/null 2>&1 && \
                [ -f "$icons_root/index.theme" ]; then
            gtk-update-icon-cache -f -t "$icons_root" >/dev/null 2>&1 || true
        fi
        ;;
esac

if [ "$failed" = 1 ] || [ "$unsafe" = 1 ]; then
    warn "some paths could not be removed"
    exit 1
fi

say "CIS removed."
