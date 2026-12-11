"""Tests for scripts/install.sh and its --update flow."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ICON_ID = "io.github.KeebleGH.CIS"
ICON_FILES = (
    (
        "data/icons/hicolor/scalable/apps/" + ICON_ID + ".svg",
        "icons/hicolor/scalable/apps/" + ICON_ID + ".svg",
    ),
    (
        "data/icons/hicolor/symbolic/apps/" + ICON_ID + "-symbolic.svg",
        "icons/hicolor/symbolic/apps/" + ICON_ID + "-symbolic.svg",
    ),
)

GIT = shutil.which("git")
PYTHON = shutil.which("python3")
SH = shutil.which("sh")

pytestmark = pytest.mark.skipif(
    not (GIT and PYTHON and SH),
    reason="installer tests need sh, git, and python3",
)


def make_env(tmp_path: Path) -> dict[str, str]:
    """Build a subprocess environment isolated from the real user dirs."""
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("FANART_SORT_", "CIS_")):
            env.pop(key)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_CEILING_DIRECTORIES"):
        env.pop(key, None)
    env.update(
        {
            "HOME": str(home),
            "XDG_BIN_HOME": str(tmp_path / "xdg-bin"),
            "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
            "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return env


def run_install(
    repo: Path, env: dict[str, str], *args: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [SH, str(repo / "scripts" / "install.sh"), *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def run_uninstall(
    repo: Path, env: dict[str, str], *args: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [SH, str(repo / "scripts" / "uninstall.sh"), *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def install_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_home = tmp_path / "xdg-data"
    return (
        tmp_path / "xdg-bin" / "cis",
        data_home / "applications" / f"{ICON_ID}.desktop",
        data_home / "cis" / "installed.json",
    )


def source_version(repo: Path) -> str:
    text = (repo / "cis" / "core.py").read_text(encoding="utf-8")
    match = re.search(r'^VERSION = "([^"]*)"', text, re.MULTILINE)
    assert match is not None
    return match.group(1)


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_CEILING_DIRECTORIES"):
        env.pop(key, None)
    env.update(
        {
            "GIT_AUTHOR_NAME": "CIS Tests",
            "GIT_AUTHOR_EMAIL": "tests@example.invalid",
            "GIT_COMMITTER_NAME": "CIS Tests",
            "GIT_COMMITTER_EMAIL": "tests@example.invalid",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return env


def git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [GIT, "-C", str(cwd), *args],
        env=git_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and result.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed in {cwd}:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def short_commit(repo: Path) -> str:
    return git(repo, "rev-parse", "--short", "HEAD").stdout.strip()


def copy_skeleton_file(root: Path, relative: str) -> None:
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / relative, destination)


def make_skeleton(root: Path, version: str = "0.6.0") -> None:
    """Create the smallest checkout the installer knows how to handle."""
    copy_skeleton_file(root, "bin/cis")
    copy_skeleton_file(root, "scripts/install.sh")
    copy_skeleton_file(root, "scripts/uninstall.sh")
    copy_skeleton_file(root, "packaging/cis.desktop.in")
    for source, _ in ICON_FILES:
        copy_skeleton_file(root, source)
    core = root / "cis" / "core.py"
    core.parent.mkdir(parents=True, exist_ok=True)
    core.write_text(f'VERSION = "{version}"\n', encoding="utf-8")


def make_git_repo(tmp_path: Path, version: str = "0.6.0") -> SimpleNamespace:
    """Create a bare origin, a seed commit, and a clone to update."""
    bare = tmp_path / "origin.git"
    bare.mkdir()
    git(bare, "init", "--bare")

    seed = tmp_path / "seed"
    make_skeleton(seed, version)
    git(seed, "init")
    git(seed, "add", "-A")
    git(seed, "commit", "-m", "Initial release")
    git(seed, "branch", "-m", "main")
    git(seed, "remote", "add", "origin", str(bare))
    git(seed, "push", "-u", "origin", "main")
    git(bare, "symbolic-ref", "HEAD", "refs/heads/main")

    work = tmp_path / "work"
    git(tmp_path, "clone", str(bare), str(work))
    return SimpleNamespace(bare=bare, work=work, branch="main")


def push_new_version(
    repo: SimpleNamespace, tmp_path: Path, version: str = "0.7.0"
) -> str:
    updater = tmp_path / f"updater-{version}"
    git(tmp_path, "clone", str(repo.bare), str(updater))
    (updater / "cis" / "core.py").write_text(
        f'VERSION = "{version}"\n', encoding="utf-8"
    )
    git(updater, "add", "cis/core.py")
    git(updater, "commit", "-m", f"Release {version}")
    git(updater, "push", "origin", repo.branch)
    return git(updater, "rev-parse", "--short", "HEAD").stdout.strip()


def test_fresh_install_creates_launcher_icons_desktop_and_metadata(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    result = run_install(REPO_ROOT, env)
    assert result.returncode == 0, result.stderr

    launcher, desktop, metadata = install_paths(tmp_path)

    assert launcher.is_symlink()
    assert launcher.resolve() == (REPO_ROOT / "bin" / "cis").resolve()

    assert desktop.is_file()
    desktop_text = desktop.read_text(encoding="utf-8")
    exec_line = next(
        line for line in desktop_text.splitlines() if line.startswith("Exec=")
    )
    assert str(REPO_ROOT / "bin" / "cis") in exec_line
    assert exec_line.endswith(" %f")

    for source_relative, installed_relative in ICON_FILES:
        installed = tmp_path / "xdg-data" / installed_relative
        source = REPO_ROOT / source_relative
        assert installed.read_bytes() == source.read_bytes()

    assert metadata.is_file()
    data = json.loads(metadata.read_text(encoding="utf-8"))
    assert data["version"] == source_version(REPO_ROOT)
    assert data["commit"] == short_commit(REPO_ROOT)
    installed_at = datetime.fromisoformat(data["installed_at"])
    assert installed_at.tzinfo is not None


def test_reinstall_is_idempotent(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    first = run_install(REPO_ROOT, env)
    assert first.returncode == 0, first.stderr

    launcher, desktop, metadata = install_paths(tmp_path)

    def snapshot() -> dict[str, object]:
        data = json.loads(metadata.read_text(encoding="utf-8"))
        data.pop("installed_at")
        return {
            "link": os.readlink(launcher),
            "desktop": desktop.read_bytes(),
            "icons": [
                (tmp_path / "xdg-data" / relative).read_bytes()
                for _, relative in ICON_FILES
            ],
            "metadata": data,
        }

    before = snapshot()

    second = run_install(REPO_ROOT, env)
    assert second.returncode == 0, second.stderr
    assert snapshot() == before


def test_update_fast_forwards_and_records_new_version(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    new_commit = push_new_version(repo, tmp_path)
    env = make_env(tmp_path)
    # Untracked files must not block an update.
    (repo.work / "local-notes.txt").write_text("scratch\n", encoding="utf-8")

    result = run_install(repo.work, env, "--update")
    assert result.returncode == 0, result.stderr
    assert "Updating CIS 0.6.0" in result.stdout
    assert "0.6.0 (" in result.stdout
    assert "→ 0.7.0 (" in result.stdout

    assert short_commit(repo.work) == new_commit
    assert source_version(repo.work) == "0.7.0"

    launcher, desktop, metadata = install_paths(tmp_path)
    assert launcher.resolve() == (repo.work / "bin" / "cis").resolve()
    assert desktop.is_file()

    data = json.loads(metadata.read_text(encoding="utf-8"))
    assert data["version"] == "0.7.0"
    assert data["commit"] == new_commit
    assert datetime.fromisoformat(data["installed_at"]).tzinfo is not None


def test_update_refuses_tracked_local_modifications(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)

    installed = run_install(repo.work, env)
    assert installed.returncode == 0, installed.stderr

    launcher, desktop, metadata = install_paths(tmp_path)
    metadata_before = metadata.read_bytes()
    desktop_before = desktop.read_bytes()
    link_before = os.readlink(launcher)
    commit_before = short_commit(repo.work)

    push_new_version(repo, tmp_path)

    core = repo.work / "cis" / "core.py"
    core.write_text(
        core.read_text(encoding="utf-8") + "# local edit\n", encoding="utf-8"
    )

    result = run_install(repo.work, env, "--update")
    assert result.returncode != 0
    assert "local changes" in result.stderr
    assert "commit or stash" in result.stderr

    assert short_commit(repo.work) == commit_before
    assert source_version(repo.work) == "0.6.0"
    assert metadata.read_bytes() == metadata_before
    assert os.readlink(launcher) == link_before
    assert desktop.read_bytes() == desktop_before


def test_update_requires_a_git_checkout(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    result = run_install(plain, env, "--update")
    assert result.returncode != 0
    assert "not at the root of a git checkout" in result.stderr
    assert "re-clone" in result.stderr

    launcher, _, metadata = install_paths(tmp_path)
    assert not launcher.exists()
    assert not metadata.exists()


def test_help_prints_usage_and_unknown_options_exit_2(tmp_path: Path) -> None:
    env = make_env(tmp_path)

    help_result = run_install(REPO_ROOT, env, "--help")
    assert help_result.returncode == 0
    assert "Usage: scripts/install.sh" in help_result.stdout
    assert "--update" in help_result.stdout

    short_help = run_install(REPO_ROOT, env, "-h")
    assert short_help.returncode == 0
    assert "Usage: scripts/install.sh" in short_help.stdout

    for argument in ("--bogus", "unexpected"):
        result = run_install(REPO_ROOT, env, argument)
        assert result.returncode == 2
        assert "unknown option" in result.stderr
        assert "Usage: scripts/install.sh" in result.stderr

    launcher, _, _ = install_paths(tmp_path)
    assert not launcher.exists()


def test_nested_checkout_is_not_treated_as_top_level(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    nested = parent / "fanart"
    make_skeleton(nested)
    git(parent, "init")
    git(parent, "add", "-A")
    git(parent, "commit", "-m", "Parent repository")

    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(tmp_path)

    installed = run_install(nested, env)
    assert installed.returncode == 0, installed.stderr

    _, _, metadata = install_paths(tmp_path)
    data = json.loads(metadata.read_text(encoding="utf-8"))
    assert data["version"] == "0.6.0"
    assert data["commit"] == "unknown"
    metadata_before = metadata.read_bytes()

    result = run_install(nested, env, "--update")
    assert result.returncode != 0
    assert "not at the root of a git checkout" in result.stderr
    assert "Installing CIS" not in result.stdout
    assert metadata.read_bytes() == metadata_before


def test_non_git_install_records_unknown_commit(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr

    _, _, metadata = install_paths(tmp_path)
    data = json.loads(metadata.read_text(encoding="utf-8"))
    assert data["version"] == "0.6.0"
    assert data["commit"] == "unknown"


def test_update_pull_failure_preserves_previous_install(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)
    installed = run_install(repo.work, env)
    assert installed.returncode == 0, installed.stderr

    launcher, desktop, metadata = install_paths(tmp_path)
    state = (os.readlink(launcher), desktop.read_bytes(), metadata.read_bytes())

    git(repo.work, "remote", "set-url", "origin", str(tmp_path / "missing.git"))

    result = run_install(repo.work, env, "--update")
    assert result.returncode != 0
    assert "git pull --ff-only failed" in result.stderr
    assert "Installing CIS" not in result.stdout
    assert (
        os.readlink(launcher),
        desktop.read_bytes(),
        metadata.read_bytes(),
    ) == state


def test_update_refuses_non_fast_forward(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)
    installed = run_install(repo.work, env)
    assert installed.returncode == 0, installed.stderr

    _, _, metadata = install_paths(tmp_path)
    metadata_before = metadata.read_bytes()

    push_new_version(repo, tmp_path)
    core = repo.work / "cis" / "core.py"
    core.write_text('VERSION = "0.6.1-local"\n', encoding="utf-8")
    git(repo.work, "add", "cis/core.py")
    git(repo.work, "commit", "-m", "Local work")
    commit_before = short_commit(repo.work)

    result = run_install(repo.work, env, "--update")
    assert result.returncode != 0
    assert "git pull --ff-only failed" in result.stderr
    assert "Installing CIS" not in result.stdout
    assert short_commit(repo.work) == commit_before
    assert metadata.read_bytes() == metadata_before


def test_update_rejects_detached_head(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)
    git(repo.work, "checkout", "--detach")

    result = run_install(repo.work, env, "--update")
    assert result.returncode == 1
    assert "detached HEAD" in result.stderr
    assert "check out a branch" in result.stderr

    launcher, _, metadata = install_paths(tmp_path)
    assert not launcher.exists()
    assert not metadata.exists()


def test_update_rejects_branch_without_upstream(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)
    git(repo.work, "branch", "--unset-upstream")

    result = run_install(repo.work, env, "--update")
    assert result.returncode == 1
    assert "has no upstream" in result.stderr
    assert "git branch --set-upstream-to" in result.stderr

    launcher, _, metadata = install_paths(tmp_path)
    assert not launcher.exists()
    assert not metadata.exists()


def test_update_with_configured_upstream_and_missing_tracking_ref(
    tmp_path: Path,
) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)
    installed = run_install(repo.work, env)
    assert installed.returncode == 0, installed.stderr

    _, _, metadata = install_paths(tmp_path)
    assert json.loads(metadata.read_text(encoding="utf-8"))["version"] == "0.6.0"

    git(repo.work, "update-ref", "-d", "refs/remotes/origin/main")
    unresolved = git(
        repo.work,
        "rev-parse",
        "--abbrev-ref",
        "--symbolic-full-name",
        "@{u}",
        check=False,
    )
    assert unresolved.returncode != 0

    new_commit = push_new_version(repo, tmp_path)
    result = run_install(repo.work, env, "--update")
    assert result.returncode == 0, result.stderr
    assert short_commit(repo.work) == new_commit

    new_data = json.loads(metadata.read_text(encoding="utf-8"))
    assert new_data["version"] == "0.7.0"
    assert new_data["commit"] == new_commit


def test_update_reports_corrupt_index(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)
    (repo.work / ".git" / "index").write_bytes(b"not a git index")

    result = run_install(repo.work, env, "--update")
    assert result.returncode == 1
    assert "could not inspect the working tree" in result.stderr
    assert "commit or stash" not in result.stderr

    launcher, _, metadata = install_paths(tmp_path)
    assert not launcher.exists()
    assert not metadata.exists()


def test_metadata_write_failure_warns_but_installs(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    metadata_file = tmp_path / "xdg-data" / "cis" / "installed.json"
    metadata_file.mkdir(parents=True)

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert "could not write install metadata" in result.stderr
    assert "Traceback" not in result.stderr

    launcher, desktop, _ = install_paths(tmp_path)
    assert launcher.is_symlink()
    assert desktop.is_file()
    assert metadata_file.is_dir()


def test_uninstall_removes_metadata_and_cleans_data_dir(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    installed = run_install(plain, env)
    assert installed.returncode == 0, installed.stderr

    launcher, desktop, metadata = install_paths(tmp_path)
    metadata_dir = metadata.parent
    assert sorted(entry.name for entry in metadata_dir.iterdir()) == [
        "installed.json"
    ]

    result = run_uninstall(plain, env, "--yes", "--force")
    assert result.returncode == 0, result.stderr
    assert "CIS removed." in result.stdout
    assert not launcher.exists()
    assert not desktop.exists()
    assert not metadata.exists()
    assert not metadata_dir.exists()


def test_uninstall_keep_venv_removes_metadata_but_keeps_venv(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    installed = run_install(plain, env)
    assert installed.returncode == 0, installed.stderr

    launcher, desktop, metadata = install_paths(tmp_path)
    marker = metadata.parent / "ml-venv" / "marker"
    marker.parent.mkdir(parents=True)
    marker.write_text("keep me\n", encoding="utf-8")

    result = run_uninstall(plain, env, "--yes", "--force", "--keep-venv")
    assert result.returncode == 0, result.stderr
    assert "CIS removed." in result.stdout
    assert not launcher.exists()
    assert not desktop.exists()
    assert not metadata.exists()
    assert marker.read_text(encoding="utf-8") == "keep me\n"


def test_update_over_existing_install_overwrites_metadata(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path)
    env = make_env(tmp_path)
    installed = run_install(repo.work, env)
    assert installed.returncode == 0, installed.stderr

    _, _, metadata = install_paths(tmp_path)
    old_data = json.loads(metadata.read_text(encoding="utf-8"))
    assert old_data["version"] == "0.6.0"

    new_commit = push_new_version(repo, tmp_path)
    result = run_install(repo.work, env, "--update")
    assert result.returncode == 0, result.stderr

    new_data = json.loads(metadata.read_text(encoding="utf-8"))
    assert new_data["version"] == "0.7.0"
    assert new_data["commit"] == new_commit
    assert new_data["commit"] != old_data["commit"]


def test_install_removes_legacy_launcher_symlink(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    bin_dir = tmp_path / "xdg-bin"
    bin_dir.mkdir()
    legacy = bin_dir / "fanart-sort"
    legacy.symlink_to(plain / "bin" / "fanart-sort")

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert not legacy.is_symlink()
    assert not legacy.exists()
    assert (bin_dir / "cis").is_symlink()


def test_install_leaves_symlink_to_unrelated_target_untouched(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    bin_dir = tmp_path / "xdg-bin"
    bin_dir.mkdir()
    target = tmp_path / "elsewhere" / "fanart-sort"
    target.parent.mkdir()
    target.write_text("#!/bin/sh\nexec /usr/bin/other\n", encoding="utf-8")
    legacy = bin_dir / "fanart-sort"
    legacy.symlink_to(target)

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert legacy.is_symlink()
    assert os.readlink(legacy) == str(target)
    assert "not installed by this app" in result.stderr


def test_install_removes_legacy_marker_launcher_file(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    bin_dir = tmp_path / "xdg-bin"
    bin_dir.mkdir()
    legacy = bin_dir / "fanart-sort"
    legacy.write_text(
        "#!/bin/sh\n# fanart-sort launcher\n"
        "exec python3 -m fanartsort \"$@\"\n",
        encoding="utf-8",
    )

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert not legacy.exists()
    assert not legacy.is_symlink()
    assert "not installed by this app" not in result.stderr


def test_install_removes_symlink_to_legacy_marker_launcher(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    bin_dir = tmp_path / "xdg-bin"
    bin_dir.mkdir()
    target = tmp_path / "elsewhere" / "fanart-sort"
    target.parent.mkdir()
    target.write_text(
        "#!/bin/sh\n# fanart-sort launcher\n"
        "exec python3 -m fanartsort \"$@\"\n",
        encoding="utf-8",
    )
    legacy = bin_dir / "fanart-sort"
    legacy.symlink_to(target)

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert not legacy.is_symlink()
    assert not legacy.exists()
    assert target.is_file()


def test_install_removes_legacy_desktop_and_icons(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    data_home = tmp_path / "xdg-data"
    legacy_id = "io.github.fanartsort.FanartSorter"
    desktop = data_home / "applications" / f"{legacy_id}.desktop"
    icon = data_home / "icons" / "hicolor" / "scalable" / "apps" / (
        f"{legacy_id}.svg"
    )
    symbolic = data_home / "icons" / "hicolor" / "symbolic" / "apps" / (
        f"{legacy_id}-symbolic.svg"
    )
    for path in (desktop, icon, symbolic):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("legacy\n", encoding="utf-8")

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert not desktop.exists()
    assert not icon.exists()
    assert not symbolic.exists()


def test_install_migrates_legacy_metadata(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    legacy_dir = tmp_path / "xdg-data" / "fanart-sort"
    legacy_dir.mkdir(parents=True)
    legacy = legacy_dir / "installed.json"
    legacy.write_text('{"version": "0.5.0"}\n', encoding="utf-8")

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert not legacy.exists()
    assert not legacy_dir.exists()

    _, _, metadata = install_paths(tmp_path)
    assert metadata.is_file()
    assert json.loads(metadata.read_text(encoding="utf-8"))["version"] == "0.6.0"


def test_install_leaves_unrelated_legacy_launcher_untouched(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)

    bin_dir = tmp_path / "xdg-bin"
    bin_dir.mkdir()
    unrelated = bin_dir / "fanart-sort"
    unrelated.write_text("#!/bin/sh\necho not ours\n", encoding="utf-8")

    result = run_install(plain, env)
    assert result.returncode == 0, result.stderr
    assert unrelated.read_text(encoding="utf-8") == "#!/bin/sh\necho not ours\n"
    assert "not installed by this app" in result.stderr


def legacy_paths(tmp_path: Path) -> SimpleNamespace:
    """Create the old Fanart Sorter data locations and return their paths."""
    data_home = tmp_path / "xdg-data"
    cache_home = tmp_path / "xdg-cache"
    legacy_data = data_home / "fanart-sort"
    venv = legacy_data / "ml-venv"
    cache = cache_home / "fanart-sort"

    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("", encoding="utf-8")
    (venv / "marker").write_text("keep me\n", encoding="utf-8")

    (cache / "models").mkdir(parents=True)
    (cache / "models" / "weights.bin").write_text("w", encoding="utf-8")
    (cache / "embeddings").mkdir()
    (cache / "embeddings" / "vec.json").write_text("e", encoding="utf-8")
    (cache / "bootstrap.log").write_text("log\n", encoding="utf-8")

    legacy_id = "io.github.fanartsort.FanartSorter"
    desktop = data_home / "applications" / f"{legacy_id}.desktop"
    icon = data_home / "icons" / "hicolor" / "scalable" / "apps" / (
        f"{legacy_id}.svg"
    )
    symbolic = data_home / "icons" / "hicolor" / "symbolic" / "apps" / (
        f"{legacy_id}-symbolic.svg"
    )
    for path in (desktop, icon, symbolic):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("legacy\n", encoding="utf-8")

    metadata = legacy_data / "installed.json"
    metadata.write_text('{"version": "0.5.0"}\n', encoding="utf-8")

    return SimpleNamespace(
        data=legacy_data,
        venv=venv,
        cache=cache,
        desktop=desktop,
        icon=icon,
        symbolic=symbolic,
        metadata=metadata,
    )


def run_uninstall_on_skeleton(
    tmp_path: Path, *args: str
) -> tuple[subprocess.CompletedProcess, SimpleNamespace]:
    plain = tmp_path / "plain"
    make_skeleton(plain)
    env = make_env(tmp_path)
    env["GIT_CEILING_DIRECTORIES"] = str(plain)
    paths = legacy_paths(tmp_path)
    result = run_uninstall(plain, env, "--yes", "--force", *args)
    return result, paths


def test_uninstall_removes_legacy_paths(tmp_path: Path) -> None:
    result, paths = run_uninstall_on_skeleton(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "CIS removed." in result.stdout
    assert not paths.venv.exists()
    assert not paths.cache.exists()
    assert not paths.desktop.exists()
    assert not paths.icon.exists()
    assert not paths.symbolic.exists()
    assert not paths.metadata.exists()
    assert not paths.data.exists()


def test_uninstall_keep_venv_protects_the_legacy_venv(tmp_path: Path) -> None:
    result, paths = run_uninstall_on_skeleton(tmp_path, "--keep-venv")

    assert result.returncode == 0, result.stderr
    assert (paths.venv / "marker").read_text(encoding="utf-8") == "keep me\n"
    assert not paths.metadata.exists()


def test_uninstall_keep_cache_protects_the_legacy_cache(tmp_path: Path) -> None:
    result, paths = run_uninstall_on_skeleton(tmp_path, "--keep-cache")

    assert result.returncode == 0, result.stderr
    assert (paths.cache / "bootstrap.log").is_file()
    assert (paths.cache / "models" / "weights.bin").is_file()
    assert (paths.cache / "embeddings" / "vec.json").is_file()
    assert not paths.metadata.exists()


def test_uninstall_keep_models_protects_only_legacy_models(
    tmp_path: Path,
) -> None:
    result, paths = run_uninstall_on_skeleton(tmp_path, "--keep-models")

    assert result.returncode == 0, result.stderr
    assert (paths.cache / "models" / "weights.bin").is_file()
    assert not (paths.cache / "embeddings").exists()
    assert not (paths.cache / "bootstrap.log").exists()
    assert not paths.metadata.exists()
