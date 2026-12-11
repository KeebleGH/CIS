"""XDG paths, markers and logging for the private ML environment."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .status import EnvironmentStatus


ENV_VAR = "CIS_ML_ENV"

AUTO_VAR = "CIS_ML_AUTO_INSTALL"

REEXEC_VAR = "CIS_ML_REEXEC"

MARKER_NAME = ".cis-ml-ready.json"

REQUIREMENTS = (
    "numpy>=1.26",
    "Pillow>=10",
    "onnxruntime>=1.17",
)

def _xdg_dir(variable: str, fallback: str) -> Path:
    value = os.environ.get(variable)
    if value:
        candidate = Path(value).expanduser()
        if candidate.is_absolute():
            return candidate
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

def requirements_file() -> Path:
    """Return a requirements file, creating a cache fallback if needed."""

    root = Path(__file__).resolve().parents[2]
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

def requirements_fingerprint(path: Path | None = None) -> str:
    target = requirements_file() if path is None else Path(path)
    try:
        data = target.read_bytes()
    except OSError:
        data = b""
    return hashlib.sha256(data).hexdigest()
