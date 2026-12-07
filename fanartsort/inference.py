"""ONNX inference for the CLIP image embedder.

The heavy dependencies (``onnxruntime``, ``numpy``, ``Pillow``) are optional
and loaded lazily, so the rest of fanart-sort keeps working when the CLIP
suggestion extra is not installed.  Nothing here imports GTK, and the
preprocessing functions can be tested with a fake ONNX session.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from .ml_env import install_hint
from .model_catalog import ModelSpec

try:  # pragma: no cover - exercised through the fake-session tests
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:  # pragma: no cover
    from PIL import Image, ImageOps
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]


class InferenceError(RuntimeError):
    """Base class for inference and preprocessing failures."""


class MissingDependencyError(InferenceError):
    """An optional runtime dependency is not installed."""


class ModelOutputError(InferenceError):
    """The ONNX model returned something the wrapper does not understand."""


def _require_numpy() -> Any:
    if np is None:
        raise MissingDependencyError(
            "numpy is required for CLIP suggestions.\n" + install_hint()
        )
    return np


def _require_pillow() -> Any:
    if Image is None or ImageOps is None:
        raise MissingDependencyError(
            "Pillow is required for CLIP suggestions.\n" + install_hint()
        )
    return Image


def _require_onnxruntime() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError(
            "onnxruntime is required for CLIP suggestions.\n"
            + install_hint()
        ) from exc
    return ort


def _to_rgb(image: Any) -> Any:
    """Load *image* upright, composite transparency on white, return RGB."""

    Image = _require_pillow()
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            opened.load()
            if getattr(opened, "is_animated", False):
                opened.seek(0)
            img = opened.copy()
    else:
        img = image
        if getattr(img, "is_animated", False):
            img.seek(0)

    if ImageOps is not None:
        img = ImageOps.exif_transpose(img)

    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB")
    return img.convert("RGB")


def _input_layout(shape: Sequence[Any], default: str) -> str:
    if len(shape) == 4:
        if shape[-1] == 3:
            return "nhwc"
        if shape[1] == 3:
            return "nchw"
    return default


def _session_options(ort: Any, threads: int | None) -> Any:
    options = ort.SessionOptions()
    if threads is None:
        threads = max(1, min(4, os.cpu_count() or 1))
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    return options


_NATIVE_STDERR_LOCK = threading.Lock()


@contextmanager
def _quiet_onnx_schema_errors() -> Iterator[None]:
    """Hide duplicate-schema diagnostics emitted by some ONNX Runtime builds.

    Debian's onnxruntime 1.21, for example, writes hundreds of ``Schema
    error: ... already registered`` lines directly to file descriptor 2 when
    the first session is created.  They are harmless but swamp a terminal or
    the journal.  Capture native stderr for the duration of session creation
    and re-emit everything except those specific lines.
    """

    if os.name != "posix":
        yield
        return

    with _NATIVE_STDERR_LOCK:
        try:
            sys.stderr.flush()
        except Exception:
            pass
        saved_fd = os.dup(2)
        capture = tempfile.TemporaryFile()
        try:
            os.dup2(capture.fileno(), 2)
            yield
        finally:
            try:
                sys.stderr.flush()
            except Exception:
                pass
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            capture.seek(0)
            data = capture.read()
            capture.close()
            for line in data.splitlines(keepends=True):
                if b"Schema error:" in line or not line.strip():
                    continue
                try:
                    os.write(2, line)
                except OSError:
                    pass


def _load_preprocessor(path: Path, spec: ModelSpec) -> dict[str, Any]:
    if spec.preprocess != "clip":
        raise InferenceError(
            f"{spec.id}: unsupported preprocessing {spec.preprocess!r}"
        )

    shortest = 224
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]
    crop = spec.input_size
    resample = 3  # PIL BICUBIC in Hugging Face preprocessing configs

    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict):
            crop_size = data.get("crop_size")
            if isinstance(crop_size, dict) and crop_size.get("height"):
                crop = int(crop_size["height"])
            elif isinstance(crop_size, int):
                crop = crop_size
            size = data.get("size")
            if isinstance(size, dict):
                if size.get("shortest_edge"):
                    shortest = int(size["shortest_edge"])
                elif size.get("height"):
                    shortest = int(size["height"])
            elif isinstance(size, int):
                shortest = size
            if isinstance(data.get("image_mean"), list):
                mean = [float(value) for value in data["image_mean"]]
            if isinstance(data.get("image_std"), list):
                std = [float(value) for value in data["image_std"]]
            if isinstance(data.get("resample"), int):
                resample = int(data["resample"])

    return {
        "shortest_edge": max(1, shortest),
        "crop_size": max(1, crop),
        "mean": mean,
        "std": std,
        "resample": resample,
    }


class ImageEmbedder:
    """CLIP image encoder returning unit-length embeddings.

    Session creation is lazy.  ``load()`` can be called on a worker thread to
    turn model/session problems into a setup error before the first scan.
    """

    def __init__(
        self,
        model_dir: Path,
        spec: ModelSpec,
        *,
        session: Any | None = None,
        threads: int | None = None,
    ) -> None:
        if spec.role != "embedder":
            raise ValueError(f"{spec.id} is not an embedder")
        self.model_dir = Path(model_dir)
        self.spec = spec
        self.threads = threads

        preprocessor = spec.preprocessor_file
        config_path = (
            self.model_dir / preprocessor.path
            if preprocessor is not None
            else self.model_dir / "preprocessor_config.json"
        )
        self.config = _load_preprocessor(config_path, spec)

        self._session = session
        self._input_name: str | None = None
        self._output_name: str | None = None
        self._layout: str | None = None
        self._lock = threading.Lock()

    def _ensure_session(self) -> None:
        if self._session is not None and self._input_name is not None:
            return
        if self._session is None:
            ort = _require_onnxruntime()
            model_path = self.model_dir / self.spec.onnx_file.path
            if not model_path.is_file():
                raise InferenceError(f"ONNX model not found: {model_path}")
            with _quiet_onnx_schema_errors():
                self._session = ort.InferenceSession(
                    str(model_path),
                    sess_options=_session_options(ort, self.threads),
                    providers=["CPUExecutionProvider"],
                )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise InferenceError(f"{self.spec.id}: model has no inputs/outputs")
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self._layout = _input_layout(inputs[0].shape, default="nchw")

    def load(self) -> None:
        """Create the ONNX session now and surface load failures early.

        ``embed`` and ``embed_many`` load lazily too.  A UI can call this on a
        worker thread so model/session problems are reported separately from
        per-image scan errors.
        """

        with self._lock:
            self._ensure_session()

    def _preprocess_one(self, image: Any) -> Any:
        np = _require_numpy()
        Image = _require_pillow()

        config = self.config
        target_short = config["shortest_edge"]
        crop = config["crop_size"]
        img = _to_rgb(image)

        width, height = img.size
        if width <= height:
            new_width = target_short
            new_height = max(crop, round(height * target_short / width))
        else:
            new_height = target_short
            new_width = max(crop, round(width * target_short / height))
        resample = Image.Resampling.BICUBIC
        try:
            resample = Image.Resampling(config["resample"])
        except (ValueError, KeyError):
            pass
        if img.size != (new_width, new_height):
            img = img.resize((new_width, new_height), resample)

        left = max(0, (new_width - crop) // 2)
        top = max(0, (new_height - crop) // 2)
        img = img.crop((left, top, left + crop, top + crop))

        array = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.asarray(config["mean"], dtype=np.float32)
        std = np.asarray(config["std"], dtype=np.float32)
        array = (array - mean) / std
        array = np.transpose(array, (2, 0, 1))
        return array.astype(np.float32, copy=False)

    def _batch(self, images: Sequence[Any]) -> Any:
        np = _require_numpy()
        arrays = [self._preprocess_one(image) for image in images]
        if self._layout == "nhwc":
            arrays = [np.transpose(array, (1, 2, 0)) for array in arrays]
        return np.stack(arrays, axis=0)

    def _normalize(self, output: Any) -> Any:
        np = _require_numpy()
        array = np.asarray(output, dtype=np.float32)
        if array.ndim == 3:
            # Sequence output (some CLIP exports). Mean-pool the tokens.
            array = array.mean(axis=1)
        elif array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2:
            raise ModelOutputError(
                f"{self.spec.id}: unexpected output shape {array.shape}"
            )

        norms = np.linalg.norm(array, axis=1, keepdims=True)
        return array / np.maximum(norms, 1e-12)

    def embed_many(self, images: Sequence[Any]) -> Any:
        np = _require_numpy()
        if not images:
            return np.zeros((0, int(self.spec.embed_dim)), dtype=np.float32)
        with self._lock:
            self._ensure_session()
            assert self._session is not None
            batch = self._batch(images)
            outputs = self._session.run(
                [self._output_name], {self._input_name: batch}
            )
        if not outputs:
            raise ModelOutputError(f"{self.spec.id}: model returned nothing")
        return self._normalize(outputs[0])

    def embed(self, image: Any) -> Any:
        return self.embed_many([image])[0]

    def close(self) -> None:
        with self._lock:
            self._session = None
            self._input_name = None
            self._output_name = None
            self._layout = None

    def __enter__(self) -> "ImageEmbedder":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def cosine_similarity(left: Any, right: Any) -> float:
    """Cosine similarity between two embedding vectors."""

    np = _require_numpy()
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"Embedding sizes differ: {a.size} != {b.size}")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a, b) / denominator)
