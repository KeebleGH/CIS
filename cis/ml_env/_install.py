"""Create the venv, bootstrap pip and install the ML requirements."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import paths, status
from .paths import (
    REQUIREMENTS,
    bootstrap_dir,
    default_env_dir,
    env_python,
    host_python,
    is_venv_dir,
    log,
    log_path,
    marker_path,
    requirements_file,
)
from .status import (
    EnvironmentStatus,
    InstallCancelled,
    InstallError,
    ProgressCallback,
)


def _report(
    progress: ProgressCallback | None,
    stage: str,
    message: str,
    fraction: float | None = None,
) -> None:
    if progress is None:
        return
    try:
        progress(status.InstallStage(stage, message, fraction))
    except Exception:
        # A broken progress callback must not break the installation.
        log(f"progress callback failed: {message}")

def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise InstallCancelled("dependency installation cancelled")

def _terminate(process: subprocess.Popen[str]) -> None:
    try:
        process.terminate()
    except OSError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

def _run_streaming(
    command: Sequence[str],
    *,
    stage: str,
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
) -> None:
    _check_cancel(cancel)
    log("run: " + " ".join(command))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    try:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            env=env,
        )
    except FileNotFoundError as exc:
        raise InstallError(f"command not found: {command[0]}") from exc
    except OSError as exc:
        raise InstallError(f"could not run {command[0]}: {exc}") from exc

    if process.stdout is None:
        _terminate(process)
        raise InstallError(f"could not capture output from {command[0]}")

    lines: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()

    tail: list[str] = []
    cancelled = False
    code: int | None = None
    try:
        while True:
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                break
            text = line.strip()
            if not text:
                continue
            tail.append(text)
            del tail[:-20]
            log(text)
            _report(progress, stage, text)
        if not cancelled:
            code = process.wait()
    finally:
        if code is None:
            _terminate(process)
        reader_thread.join(timeout=1.0)
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass

    if cancelled:
        raise InstallCancelled("dependency installation cancelled")

    if code != 0:
        detail = "\n".join(tail) or "no output"
        raise InstallError(
            f"{Path(command[0]).name} exited with status {code}:\n{detail}"
        )

_PIP_WHEEL_RE = re.compile(
    r"^pip-(\d+(?:\.\d+)*)-py3-none-any\.whl$"
)

def _pip_wheel_version(path: Path) -> tuple[int, ...]:
    match = _PIP_WHEEL_RE.match(path.name)
    if match is None:
        return (0,)
    return status._version_tuple(match.group(1))

def _pip_wheel_candidate(metadata: Mapping[str, Any]) -> Mapping[str, Any] | None:
    current = sys.version_info[:2]
    releases = metadata.get("releases")
    if not isinstance(releases, Mapping):
        return None
    preferred = metadata.get("info")
    preferred_version = None
    if isinstance(preferred, Mapping):
        value = preferred.get("version")
        if value:
            preferred_version = str(value)
    versions = sorted(
        (str(version) for version in releases),
        key=status._version_tuple,
        reverse=True,
    )
    if preferred_version in versions:
        versions.remove(preferred_version)
        versions.insert(0, preferred_version)
    for version in versions:
        files = releases.get(version)
        if not isinstance(files, list):
            continue
        for item in files:
            if not isinstance(item, Mapping):
                continue
            filename = str(item.get("filename") or "")
            if not filename.endswith("-py3-none-any.whl"):
                continue
            if item.get("yanked"):
                continue
            if not status._python_satisfies(item.get("requires_python"), current):
                continue
            if not item.get("url") or not item.get("digests"):
                continue
            return item
    return None

def _download_pip_wheel(
    *,
    cache: Path,
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
    urlopen: Callable[..., Any],
) -> Path:
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise InstallError(
            f"cannot create pip bootstrap cache {cache}: {exc}"
        ) from exc
    cached = [
        path
        for path in cache.glob("pip-*-py3-none-any.whl")
        if _PIP_WHEEL_RE.match(path.name)
    ]
    cached.sort(key=_pip_wheel_version, reverse=True)
    for wheel in cached:
        sidecar = wheel.with_name(wheel.name + ".sha256")
        try:
            expected_cached = sidecar.read_text(
                encoding="utf-8"
            ).strip()
        except OSError:
            continue
        try:
            actual_cached = _hash_file(wheel)
        except OSError:
            continue
        if actual_cached == expected_cached:
            return wheel
        wheel.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)

    _check_cancel(cancel)
    _report(progress, "pip", "Looking up a compatible pip wheel")
    try:
        with urlopen(
            "https://pypi.org/pypi/pip/json", timeout=60
        ) as response:
            payload = response.read()
    except TypeError:
        # A test double may not accept a timeout keyword.
        with urlopen("https://pypi.org/pypi/pip/json") as response:
            payload = response.read()
    except OSError as exc:
        raise InstallError(
            f"could not reach PyPI to bootstrap pip: {exc}"
        ) from exc

    try:
        metadata = json.loads(payload)
    except (TypeError, ValueError) as exc:
        raise InstallError(f"could not read PyPI response: {exc}") from exc

    candidate = _pip_wheel_candidate(metadata)
    if candidate is None:
        raise InstallError(
            "PyPI has no pip wheel compatible with this Python version"
        )

    filename = Path(str(candidate["filename"])).name
    url = str(candidate["url"])
    expected = str(candidate["digests"]["sha256"])
    final = cache / filename
    part = final.with_name(filename + ".part")

    if final.is_file():
        try:
            if _hash_file(final) == expected:
                try:
                    final.with_name(final.name + ".sha256").write_text(
                        expected + "\n", encoding="utf-8"
                    )
                except OSError:
                    pass
                return final
        except OSError as exc:
            raise InstallError(
                f"cannot read cached {filename}: {exc}"
            ) from exc
        final.unlink(missing_ok=True)

    _report(progress, "pip", f"Downloading {filename}")
    _check_cancel(cancel)
    try:
        with urlopen(url, timeout=60) as response:
            total = _response_length(response)
            done = 0
            digest = hashlib.sha256()
            with part.open("wb") as handle:
                while True:
                    _check_cancel(cancel)
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    handle.write(block)
                    digest.update(block)
                    done += len(block)
                    fraction = (done / total) if total else None
                    _report(
                        progress,
                        "pip",
                        f"Downloading {filename}",
                        fraction,
                    )
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise InstallError(f"could not download {filename}: {exc}") from exc

    actual = digest.hexdigest()
    if actual != expected:
        part.unlink(missing_ok=True)
        raise InstallError(
            f"{filename} failed SHA-256 verification ({actual})"
        )
    os.replace(part, final)
    try:
        final.with_name(final.name + ".sha256").write_text(
            expected + "\n", encoding="utf-8"
        )
    except OSError:
        pass
    return final

def _response_length(response: Any) -> int | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("Content-Length")
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None

def _hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()

def _create_venv(
    env_dir: Path,
    *,
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
) -> None:
    host = host_python()
    _report(progress, "environment", f"Creating {env_dir}")
    try:
        env_dir.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise InstallError(f"cannot create {env_dir.parent}: {exc}") from exc

    attempts: list[bool] = []
    if status._has_module(host, "ensurepip"):
        attempts.append(False)
    attempts.append(True)  # --without-pip, then bootstrap pip ourselves

    last_detail = ""
    for index, without_pip in enumerate(attempts):
        if index:
            _report(
                progress,
                "environment",
                "Retrying without ensurepip",
            )
            if env_dir.exists():
                _remove_environment(env_dir)
        command = [
            str(host),
            "-m",
            "venv",
            "--system-site-packages",
        ]
        if without_pip:
            command.append("--without-pip")
        command.append(str(env_dir))
        result = status._run_quiet(
            command, timeout=120, cancel=cancel, clean_env=True
        )
        if result.returncode != 0:
            last_detail = (result.stderr or result.stdout or "").strip()
            continue
        if env_python(env_dir).is_file():
            return
        last_detail = (
            f"virtual environment was created but {env_python(env_dir)} "
            "is missing"
        )

    raise InstallError(
        "could not create the private virtual environment:\n"
        + (last_detail[-2000:] or "python -m venv failed")
    )

def _pip_works(python: Path) -> bool:
    result = status._run_quiet(
        [str(python), "-m", "pip", "--version"],
        timeout=30,
        clean_env=True,
    )
    return result.returncode == 0

def _ensure_pip(
    python: Path,
    *,
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
    urlopen: Callable[..., Any],
) -> Path | None:
    if _pip_works(python):
        return None

    _report(progress, "pip", "pip is missing; bootstrapping it")
    wheel = _download_pip_wheel(
        cache=bootstrap_dir(),
        progress=progress,
        cancel=cancel,
        urlopen=urlopen,
    )
    command = [
        str(python),
        f"{wheel}/pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--no-index",
        "--find-links",
        str(wheel.parent),
        "pip",
    ]
    try:
        _run_streaming(
            command,
            stage="pip",
            progress=progress,
            cancel=cancel,
        )
    except InstallError as exc:
        log(f"pip bootstrap failed; using the wheel directly: {exc}")
        return wheel
    if _pip_works(python):
        return None
    # The pip module still does not run; use the wheel directly.
    return wheel

def _install_requirements(
    python: Path,
    wheel: Path | None,
    requirements: Path,
    *,
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
    ignore_installed: bool = False,
) -> None:
    if wheel is None:
        command = [str(python), "-m", "pip"]
    else:
        command = [str(python), f"{wheel}/pip"]
    command.extend(
        [
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--progress-bar",
            "off",
        ]
    )
    if ignore_installed:
        command.append("--ignore-installed")
    command.extend(["-r", str(requirements)])
    _report(progress, "requirements", f"Installing {requirements.name}")
    _run_streaming(
        command,
        stage="requirements",
        progress=progress,
        cancel=cancel,
    )

def _remove_environment(env_dir: Path) -> None:
    try:
        if env_dir.is_symlink() or env_dir.is_file():
            env_dir.unlink()
        else:
            shutil.rmtree(env_dir)
    except OSError as exc:
        raise InstallError(f"cannot remove {env_dir}: {exc}") from exc

def _prepare_environment(
    env_dir: Path,
    *,
    force: bool,
    progress: ProgressCallback | None,
) -> None:
    if not env_dir.exists():
        return
    if not is_venv_dir(env_dir):
        try:
            empty = not any(env_dir.iterdir())
        except OSError as exc:
            raise InstallError(f"cannot inspect {env_dir}: {exc}") from exc
        app_managed = (
            marker_path(env_dir).is_file()
            or env_dir == default_env_dir()
        )
        if empty or app_managed:
            _remove_environment(env_dir)
            return
        raise InstallError(
            f"{env_dir} exists but is not a virtual environment; "
            "move it away or set CIS_ML_ENV to another path"
        )

    app_managed = marker_path(env_dir).is_file()
    default = env_dir == default_env_dir()
    env = status.env_status(env_dir)
    if env is None:
        if force or app_managed or default:
            _report(
                progress,
                "environment",
                f"Replacing broken environment {env_dir}",
            )
            _remove_environment(env_dir)
            return
        raise InstallError(
            f"{env_dir} is a virtual environment but its Python is missing; "
            "remove it or choose another CIS_ML_ENV path"
        )
    version_mismatch = env.version != sys.version_info[:2]

    if version_mismatch and not (force or app_managed or default):
        raise InstallError(
            f"{env_dir} was created for Python "
            f"{'.'.join(str(part) for part in env.version)} but this "
            f"process uses {sys.version_info.major}."
            f"{sys.version_info.minor}; remove it or choose another "
            "CIS_ML_ENV path"
        )

    if force or app_managed or default or version_mismatch:
        _report(progress, "environment", f"Replacing old environment {env_dir}")
        _remove_environment(env_dir)

def install(
    *,
    env_dir: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    urlopen: Callable[..., Any] | None = None,
    requirements: Path | None = None,
) -> EnvironmentStatus | None:
    """Create or repair the private ML environment.

    Returns the resulting status, or ``None`` for a dry run.  ``urlopen`` is
    injectable so the installer can be tested without network access.
    """

    root = default_env_dir() if env_dir is None else Path(env_dir)
    _check_cancel(cancel)

    if dry_run:
        _report(progress, "plan", f"Environment: {root}")
        _report(progress, "plan", f"Base Python: {host_python()}")
        _report(
            progress,
            "plan",
            "Create venv with --system-site-packages"
            + ("" if status._has_module(host_python(), "ensurepip") else " --without-pip"),
        )
        _report(progress, "plan", "Bootstrap pip if necessary")
        _report(progress, "plan", "Install: " + ", ".join(REQUIREMENTS))
        _report(progress, "plan", f"Log: {log_path()}")
        return None

    if not force and status.env_usable_for_host(root, write_marker=True):
        _report(progress, "ready", f"Already ready: {root}")
        current = status.env_status(root)
        if current is not None:
            if root == default_env_dir() and not marker_path(root).is_file():
                paths._write_marker(root, current, requirements_file())
            return current

    _prepare_environment(root, force=force, progress=progress)
    if not is_venv_dir(root):
        _create_venv(root, progress=progress, cancel=cancel)
    python = env_python(root)
    opener = urlopen or urllib.request.urlopen
    wheel = _ensure_pip(
        python,
        progress=progress,
        cancel=cancel,
        urlopen=opener,
    )
    req = requirements or requirements_file()
    _install_requirements(
        python,
        wheel,
        req,
        progress=progress,
        cancel=cancel,
    )

    _check_cancel(cancel)
    _report(progress, "verify", "Verifying the installed packages")
    try:
        status._verify_imports(python)
    except InstallError:
        _report(
            progress,
            "verify",
            "Imports failed; installing isolated copies into the environment",
        )
        _install_requirements(
            python,
            wheel,
            req,
            progress=progress,
            cancel=cancel,
            ignore_installed=True,
        )
        status._verify_imports(python)
    current = status.probe(python)
    if not current.ready:
        missing = ", ".join(dep.module for dep in current.missing)
        detail = current.error or f"missing: {missing}"
        raise InstallError(
            "the private environment was installed but does not work:\n"
            + detail
            + f"\nSee {log_path()}"
        )
    if current.version != sys.version_info[:2]:
        raise InstallError(
            f"the private environment uses Python "
            f"{'.'.join(str(part) for part in current.version)}, but this "
            f"process uses {sys.version_info.major}.{sys.version_info.minor}"
        )

    paths._write_marker(root, current, req)
    _report(progress, "ready", f"Ready: {root}")
    return current
