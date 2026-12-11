"""Probe interpreters and describe ML environment readiness."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .paths import (
    AUTO_VAR,
    REEXEC_VAR,
    _env_value,
    _read_marker,
    _write_marker,
    default_env_dir,
    env_python,
    is_venv_dir,
    requirements_file,
    requirements_fingerprint,
    log,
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

ARCH_PACKAGES = (
    "python-numpy",
    "python-pillow",
    "python-onnxruntime-cpu",
)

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

def _version_tuple(value: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", value)
    return tuple(int(part) for part in parts[:3]) or (0,)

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

def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise InstallCancelled("dependency installation cancelled")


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
