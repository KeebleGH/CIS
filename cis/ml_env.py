"""Private, self-managed runtime for the optional image-recognition stack.

The GTK app and the model-management commands should keep working without
``numpy``, ``Pillow`` or ``onnxruntime``.  This module locates those packages
when they are already installed, or builds a private virtual environment that
contains them.

Arch Linux is the awkward case: ``pip`` is a separate package and some
minimal Python builds lack ``ensurepip`` (or ship an incomplete one).  When
``ensurepip`` is unavailable, or when ``python -m venv`` fails while trying to
use it, we create the venv with ``--without-pip`` and bootstrap pip from a
small, hash-checked wheel downloaded from PyPI.  No system pip and no root
access are needed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, NoReturn, Sequence

ENV_VAR = "CIS_ML_ENV"
AUTO_VAR = "CIS_ML_AUTO_INSTALL"
REEXEC_VAR = "CIS_ML_REEXEC"
MARKER_NAME = ".cis-ml-ready.json"

REQUIREMENTS = (
    "numpy>=1.26",
    "Pillow>=10",
    "onnxruntime>=1.17",
)

ARCH_PACKAGES = (
    "python-numpy",
    "python-pillow",
    "python-onnxruntime-cpu",
)


class MlEnvError(RuntimeError):
    """Base class for environment setup and restart failures."""


class InstallCancelled(MlEnvError):
    """The user cancelled a dependency installation."""


class InstallError(MlEnvError):
    """Dependency installation failed."""


class MissingMlDependency(MlEnvError):
    """The ML runtime is missing and automatic installation is disabled."""


@dataclass(frozen=True, slots=True)
class Dependency:
    module: str
    package: str
    arch_package: str


DEPENDENCIES = (
    Dependency("numpy", "numpy", "python-numpy"),
    Dependency("PIL", "Pillow", "python-pillow"),
    Dependency("onnxruntime", "onnxruntime", "python-onnxruntime-cpu"),
)


@dataclass(frozen=True, slots=True)
class EnvironmentStatus:
    """The result of probing one Python interpreter."""

    python: str
    version: tuple[int, int]
    versions: Mapping[str, str]
    missing: tuple[Dependency, ...]
    pip_version: str | None = None
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.error is None and not self.missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "python": self.python,
            "version": ".".join(str(part) for part in self.version),
            "versions": dict(self.versions),
            "missing": [dependency.module for dependency in self.missing],
            "pip": self.pip_version,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class InstallStage:
    """One progress update emitted while preparing the environment."""

    stage: str
    message: str
    fraction: float | None = None


ProgressCallback = Callable[[InstallStage], None]


def _xdg_dir(variable: str, fallback: str) -> Path:
    value = os.environ.get(variable)
    if value:
        return Path(value).expanduser()
    return Path.home() / fallback


def _env_value(variable: str, legacy: str) -> str | None:
    """Read *variable*, falling back to its legacy name."""

    value = os.environ.get(variable)
    if value is None:
        value = os.environ.get(legacy)
    return value


def cache_root() -> Path:
    return _xdg_dir("XDG_CACHE_HOME", ".cache") / "cis"


def bootstrap_dir() -> Path:
    return cache_root() / "bootstrap"


def log_path() -> Path:
    return cache_root() / "bootstrap.log"


def default_env_dir() -> Path:
    override = _env_value(ENV_VAR, "FANART_SORT_ML_ENV")
    if override:
        return Path(override).expanduser()
    return _xdg_dir("XDG_DATA_HOME", ".local/share") / "cis" / "ml-venv"


def env_python(env_dir: Path | None = None) -> Path:
    root = default_env_dir() if env_dir is None else Path(env_dir)
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def host_python() -> Path:
    """Return the interpreter to base a private environment on.

    If CIS is already running inside a virtualenv, use the base
    interpreter rather than nesting environments.
    """

    if sys.prefix != sys.base_prefix:
        base = getattr(sys, "_base_executable", None)
        if base:
            candidate = Path(base)
            if candidate.is_file():
                return candidate
    return Path(sys.executable)


def is_venv_dir(env_dir: Path) -> bool:
    return (Path(env_dir) / "pyvenv.cfg").is_file()


def marker_path(env_dir: Path | None = None) -> Path:
    root = default_env_dir() if env_dir is None else Path(env_dir)
    return root / MARKER_NAME


def _read_marker(env_dir: Path | None = None) -> dict[str, Any] | None:
    path = marker_path(env_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_marker(
    env_dir: Path, status: EnvironmentStatus, requirements: Path
) -> None:
    payload = {
        "python": ".".join(str(part) for part in status.version),
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirements": str(requirements),
        "requirements_sha256": requirements_fingerprint(requirements),
        "versions": dict(status.versions),
    }
    try:
        marker_path(env_dir).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    except OSError:
        pass


def log(message: str) -> None:
    """Append a line to the bootstrap log, ignoring logging failures."""

    path = log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message.rstrip()}\n"
            )
    except OSError:
        pass


def _dist_version(package: str) -> str:
    try:
        from importlib import metadata

        return metadata.version(package)
    except Exception:
        return "unknown"


def _find_module(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _probe_current() -> EnvironmentStatus:
    versions: dict[str, str] = {}
    missing: list[Dependency] = []
    for dependency in DEPENDENCIES:
        if not _find_module(dependency.module):
            missing.append(dependency)
        else:
            versions[dependency.package] = _dist_version(dependency.package)

    pip_version = _dist_version("pip") if _find_module("pip") else None
    return EnvironmentStatus(
        python=str(Path(sys.executable)),
        version=sys.version_info[:2],
        versions=versions,
        missing=tuple(missing),
        pip_version=pip_version,
    )


def _clean_python_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


_PROBE_SCRIPT = r"""
import importlib.metadata
import importlib.util
import json
import sys

dependencies = %(dependencies)r

result = {
    "version": [sys.version_info[0], sys.version_info[1]],
    "versions": {},
    "missing": [],
    "pip": None,
}
for module, package in dependencies:
    try:
        found = importlib.util.find_spec(module) is not None
    except Exception:
        found = False
    if not found:
        result["missing"].append(module)
        continue
    try:
        result["versions"][package] = importlib.metadata.version(package)
    except Exception:
        result["versions"][package] = "unknown"

try:
    if importlib.util.find_spec("pip") is not None:
        try:
            result["pip"] = importlib.metadata.version("pip")
        except Exception:
            result["pip"] = "unknown"
except Exception:
    pass

print(json.dumps(result))
"""


def _probe_external(python: Path) -> EnvironmentStatus:
    dependencies = tuple(
        (dependency.module, dependency.package)
        for dependency in DEPENDENCIES
    )
    script = _PROBE_SCRIPT % {"dependencies": dependencies}
    try:
        result = subprocess.run(
            [str(python), "-c", script],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            env=_clean_python_env(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return EnvironmentStatus(
            python=str(python),
            version=(0, 0),
            versions={},
            missing=tuple(DEPENDENCIES),
            error=str(exc),
        )

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        return EnvironmentStatus(
            python=str(python),
            version=(0, 0),
            versions={},
            missing=tuple(DEPENDENCIES),
            error=detail[-1000:] or f"probe exited {result.returncode}",
        )

    try:
        data = json.loads(result.stdout)
        version = tuple(int(part) for part in data["version"][:2])
        missing_modules = set(data.get("missing") or ())
        versions = {
            str(key): str(value)
            for key, value in (data.get("versions") or {}).items()
        }
        pip_version = data.get("pip")
    except (KeyError, TypeError, ValueError) as exc:
        return EnvironmentStatus(
            python=str(python),
            version=(0, 0),
            versions={},
            missing=tuple(DEPENDENCIES),
            error=f"unreadable probe output: {exc}",
        )

    missing = tuple(
        dependency
        for dependency in DEPENDENCIES
        if dependency.module in missing_modules
    )
    return EnvironmentStatus(
        python=str(python),
        version=(version if len(version) == 2 else (0, 0)),
        versions=versions,
        missing=missing,
        pip_version=pip_version,
    )


def _is_current_python(path: str | Path) -> bool:
    """True only for the exact interpreter path, not a symlink to it.

    A venv's ``bin/python`` usually resolves to the base interpreter, but it
    has different site-packages.  Comparing resolved paths would wrongly
    probe the current environment instead of the venv.
    """

    try:
        return Path(path).expanduser().absolute() == Path(
            sys.executable
        ).expanduser().absolute()
    except OSError:
        return False


def probe(python: str | Path | None = None) -> EnvironmentStatus:
    """Check one interpreter for the ML modules without importing them."""

    target = Path(sys.executable if python is None else python)
    if _is_current_python(target):
        return _probe_current()
    return _probe_external(target)


def env_status(env_dir: Path | None = None) -> EnvironmentStatus | None:
    root = default_env_dir() if env_dir is None else Path(env_dir)
    python = env_python(root)
    if not python.is_file():
        return None
    return probe(python)


def env_ready_for_host(
    env_dir: Path | None = None, *, write_marker: bool = True
) -> bool:
    """True when the private env exists, works and matches this Python."""

    root = default_env_dir() if env_dir is None else Path(env_dir)
    if not is_venv_dir(root):
        return False
    python = env_python(root)
    if not python.is_file():
        return False
    status = probe(python)
    if not status.ready:
        return False
    if not _requirements_met(status):
        return False
    if status.version != sys.version_info[:2]:
        return False
    marker = _read_marker(root)
    if marker is not None:
        marker_version = str(marker.get("python") or "")
        expected_version = (
            f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        if marker_version and marker_version != expected_version:
            return False
        marker_fingerprint = str(marker.get("requirements_sha256") or "")
        if marker_fingerprint != requirements_fingerprint():
            return False
    if marker is None:
        # A failed/interrupted install can leave importable metadata behind.
        # The marker is only written after a full import check.
        try:
            _verify_imports(python)
        except InstallError:
            return False
        if write_marker and root == default_env_dir():
            _write_marker(root, status, requirements_file())
    return True


def env_usable_for_host(
    env_dir: Path | None = None, *, write_marker: bool = False
) -> bool:
    """Like :func:`env_ready_for_host`, but also import the packages."""

    root = default_env_dir() if env_dir is None else Path(env_dir)
    if not env_ready_for_host(root, write_marker=write_marker):
        return False
    return python_ready(env_python(root))


def auto_install_enabled() -> bool:
    value = _env_value(AUTO_VAR, "FANART_SORT_ML_AUTO_INSTALL")
    if value is None:
        return True
    return value.strip().lower() not in ("0", "false", "no", "off", "never")


def reexec_attempted() -> bool:
    return _env_value(REEXEC_VAR, "FANART_SORT_ML_REEXEC") == "1"


def _read_os_release(path: Path | None = None) -> dict[str, str]:
    target = Path("/etc/os-release") if path is None else Path(path)
    data: dict[str, str] = {}
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return data
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("\"'")
        data[key.strip()] = value
    return data


def distro_name(path: Path | None = None) -> str | None:
    data = _read_os_release(path)
    return data.get("PRETTY_NAME") or data.get("NAME") or data.get("ID")


def is_arch(path: Path | None = None) -> bool:
    data = _read_os_release(path)
    values = " ".join(
        (data.get("ID") or "", data.get("ID_LIKE") or "")
    ).lower().split()
    return "arch" in values


def arch_install_command() -> str:
    return "sudo pacman -S --needed " + " ".join(ARCH_PACKAGES)


def install_hint(path: Path | None = None) -> str:
    lines = ["Run: python3 -m cis.model_cli setup"]
    if is_arch(path):
        lines.append(
            "On Arch Linux you can instead install: " + arch_install_command()
        )
    lines.append("System pip and root access are not required for setup.")
    return "\n".join(lines)


def requirements_file() -> Path:
    """Return a requirements file, creating a cache fallback if needed."""

    root = Path(__file__).resolve().parent.parent
    candidate = root / "requirements-ml.txt"
    if candidate.is_file():
        return candidate
    cache = cache_root()
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    fallback = cache / "requirements-ml.txt"
    try:
        fallback.write_text(
            "\n".join(REQUIREMENTS) + "\n", encoding="utf-8"
        )
    except OSError:
        pass
    return fallback


_REQUIREMENT_RE = re.compile(r"^([A-Za-z0-9_.-]+)\s*(.*)$")


def _requirement_specs(
    path: Path | None = None,
) -> list[tuple[str, str]]:
    target = requirements_file() if path is None else Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return []
    specs: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _REQUIREMENT_RE.match(line)
        if match is None:
            continue
        name, spec = match.groups()
        specs.append((name, spec.strip()))
    return specs


def _requirements_met(status: EnvironmentStatus) -> bool:
    available = {
        name.casefold(): version
        for name, version in status.versions.items()
    }
    for name, spec in _requirement_specs():
        version = available.get(name.casefold())
        if version is None:
            return False
        if spec and not _python_satisfies(spec, _version_tuple(version)):
            return False
    return True


def requirements_fingerprint(path: Path | None = None) -> str:
    target = requirements_file() if path is None else Path(path)
    try:
        data = target.read_bytes()
    except OSError:
        data = b""
    return hashlib.sha256(data).hexdigest()


def current_ready() -> bool:
    """Check the running interpreter, including actual imports."""

    status = probe()
    if not status.ready or not _requirements_met(status):
        return False
    try:
        import numpy  # noqa: F401
        from PIL import Image, ImageOps  # noqa: F401
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


def python_ready(python: str | Path | None = None) -> bool:
    """Check an interpreter with find_spec, version specs and real imports."""

    target = Path(sys.executable if python is None else python)
    status = probe(target)
    if not status.ready or not _requirements_met(status):
        return False
    try:
        _verify_imports(target)
    except InstallError:
        return False
    return True



def _report(
    progress: ProgressCallback | None,
    stage: str,
    message: str,
    fraction: float | None = None,
) -> None:
    if progress is None:
        return
    try:
        progress(InstallStage(stage, message, fraction))
    except Exception:
        # A broken progress callback must not break the installation.
        log(f"progress callback failed: {message}")


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise InstallCancelled("dependency installation cancelled")


def _has_module(python: Path, module: str) -> bool:
    if _is_current_python(python):
        return _find_module(module)
    result = _run_quiet(
        [
            str(python),
            "-c",
            "import importlib.util,sys; "
            "sys.exit(0 if importlib.util.find_spec(%r) else 1)" % module,
        ],
        timeout=30,
        clean_env=True,
    )
    return result.returncode == 0


def _run_quiet(
    command: Sequence[str],
    *,
    timeout: float | None = None,
    cancel: threading.Event | None = None,
    clean_env: bool = False,
) -> subprocess.CompletedProcess[str]:
    _check_cancel(cancel)
    log("run: " + " ".join(command))
    kwargs: dict[str, Any] = {}
    if clean_env:
        kwargs["env"] = _clean_python_env()
    try:
        result = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            **kwargs,
        )
    except FileNotFoundError as exc:
        raise InstallError(f"command not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise InstallError(f"command timed out: {command[0]}") from exc
    except OSError as exc:
        raise InstallError(f"could not run {command[0]}: {exc}") from exc
    _check_cancel(cancel)
    return result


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


def _version_tuple(value: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", value)
    return tuple(int(part) for part in parts[:3]) or (0,)


_PIP_WHEEL_RE = re.compile(
    r"^pip-(\d+(?:\.\d+)*)-py3-none-any\.whl$"
)


def _pip_wheel_version(path: Path) -> tuple[int, ...]:
    match = _PIP_WHEEL_RE.match(path.name)
    if match is None:
        return (0,)
    return _version_tuple(match.group(1))


def _python_satisfies(requires: str | None, current: Sequence[int]) -> bool:
    if not requires:
        return True
    current_tuple = tuple(int(part) for part in current)
    if not current_tuple:
        current_tuple = (0,)
    for clause in requires.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = re.match(r"^(~=|==|!=|>=|<=|>|<)\s*(\d+(?:\.\d+)*)", clause)
        if match is None:
            continue
        operator, text = match.groups()
        wanted = _version_tuple(text)
        length = max(len(wanted), 1)
        left = current_tuple[:length]
        right = wanted + (0,) * max(0, length - len(wanted))
        if operator == ">=" and not left >= right:
            return False
        if operator == ">" and not left > right:
            return False
        if operator == "<=" and not left <= right:
            return False
        if operator == "<" and not left < right:
            return False
        if operator == "==" and not left == right:
            return False
        if operator == "!=" and left == right:
            return False
        if operator == "~=":
            if not left >= right:
                return False
            if len(wanted) <= 2:
                upper = (wanted[0] + 1,)
            else:
                upper = wanted[:-1]
                upper = upper[:-1] + (upper[-1] + 1,)
            if not current_tuple[: len(upper)] < upper:
                return False
    return True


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
        key=_version_tuple,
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
            if not _python_satisfies(item.get("requires_python"), current):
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
    if _has_module(host, "ensurepip"):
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
        result = _run_quiet(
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
    result = _run_quiet(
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


def _verify_imports(python: Path) -> None:
    imports: list[str] = []
    for dependency in DEPENDENCIES:
        if dependency.module == "PIL":
            imports.append("from PIL import Image, ImageOps")
        else:
            imports.append(f"import {dependency.module}")
    command = "; ".join(imports)
    result = _run_quiet(
        [str(python), "-c", command],
        timeout=120,
        clean_env=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise InstallError(
            "the private environment could not import the ML packages:\n"
            + (detail[-2000:] or f"python exited {result.returncode}")
        )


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
    status = env_status(env_dir)
    if status is None:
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
    version_mismatch = status.version != sys.version_info[:2]

    if version_mismatch and not (force or app_managed or default):
        raise InstallError(
            f"{env_dir} was created for Python "
            f"{'.'.join(str(part) for part in status.version)} but this "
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
            + ("" if _has_module(host_python(), "ensurepip") else " --without-pip"),
        )
        _report(progress, "plan", "Bootstrap pip if necessary")
        _report(progress, "plan", "Install: " + ", ".join(REQUIREMENTS))
        _report(progress, "plan", f"Log: {log_path()}")
        return None

    if not force and env_usable_for_host(root, write_marker=True):
        _report(progress, "ready", f"Already ready: {root}")
        status = env_status(root)
        if status is not None:
            if root == default_env_dir() and not marker_path(root).is_file():
                _write_marker(root, status, requirements_file())
            return status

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
        _verify_imports(python)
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
        _verify_imports(python)
    status = probe(python)
    if not status.ready:
        missing = ", ".join(dep.module for dep in status.missing)
        detail = status.error or f"missing: {missing}"
        raise InstallError(
            "the private environment was installed but does not work:\n"
            + detail
            + f"\nSee {log_path()}"
        )
    if status.version != sys.version_info[:2]:
        raise InstallError(
            f"the private environment uses Python "
            f"{'.'.join(str(part) for part in status.version)}, but this "
            f"process uses {sys.version_info.major}.{sys.version_info.minor}"
        )

    _write_marker(root, status, req)
    _report(progress, "ready", f"Ready: {root}")
    return status


def _can_import_gtk(python: Path) -> tuple[bool, str]:
    script = (
        "import gi; "
        "gi.require_version('Gtk', '4.0'); "
        "gi.require_version('Adw', '1'); "
        "from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango"
    )
    result = _run_quiet(
        [str(python), "-c", script],
        timeout=30,
        clean_env=True,
    )
    if result.returncode == 0:
        return True, ""
    detail = (result.stderr or result.stdout or "").strip()
    return False, detail[-1000:]


def app_restart_supported() -> bool:
    """True when the private env can run the GTK application."""

    python = env_python()
    if not python.is_file():
        return False
    try:
        ok, _detail = _can_import_gtk(python)
    except InstallError:
        return False
    return ok


def reexec(module: str, argv: Sequence[str]) -> NoReturn:
    """Replace this process with the private environment's interpreter."""

    root = default_env_dir()
    python = env_python(root)
    if not python.is_file():
        raise MlEnvError(f"private ML environment is missing: {root}")

    if module == "cis":
        try:
            gtk_ok, detail = _can_import_gtk(python)
        except InstallError as exc:
            raise MlEnvError(
                f"cannot check GTK support in {python}: {exc}"
            ) from exc
        if not gtk_ok:
            raise MlEnvError(
                "the private ML environment cannot import GTK/gi"
                + (f":\n{detail}" if detail else ".")
            )

    env = os.environ.copy()
    env[REEXEC_VAR] = "1"
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    package_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = package_root

    command = [str(python), "-m", module, *argv]
    log("re-exec: " + " ".join(command))
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    try:
        os.execve(str(python), command, env)
    except OSError as exc:
        raise MlEnvError(f"cannot restart into {python}: {exc}") from exc
    raise AssertionError("os.execve returned unexpectedly")


def reexec_if_ready(module: str, argv: Sequence[str]) -> bool:
    """Re-exec when the private environment is ready.

    Returns ``False`` when the caller should continue in the current
    interpreter (because the packages are already available or because a
    restart would loop).
    """

    if current_ready():
        return False
    if reexec_attempted():
        return False
    if not env_usable_for_host(write_marker=True):
        return False
    reexec(module, argv)
    return True


def ensure_ml(
    *,
    module: str,
    argv: Sequence[str],
    auto: bool | None = None,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> None:
    """Make the ML runtime available for a command, installing if needed."""

    status = probe()
    if current_ready():
        return
    missing = ", ".join(dep.module for dep in status.missing)
    if not missing:
        missing = "installed versions do not satisfy requirements"
    if reexec_attempted():
        raise MissingMlDependency(
            "image recognition is still unavailable after restarting into "
            "the private environment.\n"
            f"Missing: {missing}\n" + install_hint()
        )
    if env_usable_for_host(write_marker=True):
        reexec(module, argv)

    if auto is None:
        auto = auto_install_enabled()
    if not auto:
        raise MissingMlDependency(
            f"image recognition dependencies are missing: {missing}.\n"
            + install_hint()
        )

    install(progress=progress, cancel=cancel)
    reexec(module, argv)
