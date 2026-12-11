"""Static catalog of the image-recognition models fanart-sort can use.

The catalog now contains a single model: CLIP ViT-B/32, used to compare fanart
images and recommend destination folders.  Every entry pins a Hugging Face
revision, the exact files, their sizes and SHA-256 hashes.

The module deliberately has no third-party imports: listing models, checking
what is installed, and resolving download URLs work even when onnxruntime is
not installed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Role = Literal["embedder"]
Preprocess = Literal["clip"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One file inside a model repository."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Everything needed to download, verify and run a model."""

    id: str
    label: str
    role: Role
    family: str
    repo: str
    revision: str
    files: tuple[ModelFile, ...]

    data_cutoff: str | None
    dataset_note: str
    license: str
    license_note: str

    input_size: int
    preprocess: Preprocess

    # Embedder-only metadata.
    embed_dim: int

    quality: str = ""
    experimental: bool = False
    default: bool = False

    @property
    def size_bytes(self) -> int:
        return sum(file.size for file in self.files)

    @property
    def size_label(self) -> str:
        return human_size(self.size_bytes)

    @property
    def onnx_file(self) -> ModelFile:
        for file in self.files:
            if file.path.endswith(".onnx"):
                return file
        raise ValueError(f"{self.id} has no ONNX file")

    @property
    def preprocessor_file(self) -> ModelFile | None:
        for file in self.files:
            if file.path.endswith("preprocessor_config.json"):
                return file
        return None


def human_size(size: int) -> str:
    """Format a byte count for display (decimal units, like download pages)."""

    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            decimals = 2 if unit in ("GB", "TB") and value < 10 else 1
            text = f"{value:.{decimals}f}"
            if text.endswith(".0"):
                text = text[:-2]
            return f"{text} {unit}"
        value /= 1000.0
    return f"{value:.1f} TB"


CLIP_VIT_B32 = ModelSpec(
    id="clip-vit-b32",
    label="CLIP ViT-B/32 (int8)",
    role="embedder",
    family="CLIP",
    repo="Xenova/clip-vit-base-patch32",
    revision="6b7c523703ae26e39be4b03774966f8571c7f523",
    files=(
        ModelFile(
            "onnx/vision_model_quantized.onnx",
            89_117_001,
            "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
        ),
        ModelFile(
            "preprocessor_config.json",
            520,
            "6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f",
        ),
    ),
    data_cutoff=None,
    dataset_note=(
        "OpenAI CLIP was trained on the WebImageText dataset; OpenAI has not "
        "published a data cutoff"
    ),
    license="MIT",
    license_note="",
    input_size=224,
    preprocess="clip",
    embed_dim=512,
    quality="Image-only vision tower; 512-dimensional embeddings",
    default=True,
)

MODEL_CATALOG: tuple[ModelSpec, ...] = (CLIP_VIT_B32,)

MODELS_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODEL_CATALOG}


def get_model(model_id: str) -> ModelSpec:
    try:
        return MODELS_BY_ID[model_id]
    except KeyError as exc:
        known = ", ".join(sorted(MODELS_BY_ID))
        raise KeyError(f"Unknown model {model_id!r}. Known models: {known}") from exc


def models_for_role(role: Role) -> tuple[ModelSpec, ...]:
    return tuple(spec for spec in MODEL_CATALOG if spec.role == role)


def embedder_models() -> tuple[ModelSpec, ...]:
    return models_for_role("embedder")


def default_embedder() -> ModelSpec:
    return _default_for_role("embedder")


def _default_for_role(role: Role) -> ModelSpec:
    defaults = [
        spec for spec in MODEL_CATALOG if spec.role == role and spec.default
    ]
    if len(defaults) != 1:
        raise RuntimeError(
            f"Expected exactly one default {role}, found {len(defaults)}"
        )
    return defaults[0]


def resolve_url(spec: ModelSpec, file: ModelFile) -> str:
    """Return the pinned Hugging Face download URL for *file*."""

    # Imported lazily so the catalog stays dependency-free.
    from urllib.parse import quote

    return (
        f"https://huggingface.co/{spec.repo}/resolve/"
        f"{spec.revision}/{quote(file.path, safe='/')}"
    )


def validate_catalog() -> None:
    """Fail loudly if entries disagree about ids, defaults or metadata."""

    seen: set[str] = set()
    for spec in MODEL_CATALOG:
        if spec.id in seen:
            raise ValueError(f"Duplicate model id: {spec.id}")
        seen.add(spec.id)

        if spec.role != "embedder":
            raise ValueError(f"{spec.id}: only embedder models are supported")
        if not _REVISION_RE.fullmatch(spec.revision):
            raise ValueError(f"{spec.id}: revision is not a 40-char commit")
        if not spec.files:
            raise ValueError(f"{spec.id}: no files")
        if spec.input_size <= 0:
            raise ValueError(f"{spec.id}: bad input size")
        if spec.preprocess != "clip":
            raise ValueError(f"{spec.id}: preprocess must be 'clip'")
        if spec.embed_dim <= 0:
            raise ValueError(f"{spec.id}: bad embedding size")
        if spec.preprocessor_file is None:
            raise ValueError(
                f"{spec.id}: embedder needs preprocessor_config.json"
            )

        for file in spec.files:
            parts = Path(file.path).parts
            if not parts or Path(file.path).is_absolute() or ".." in parts:
                raise ValueError(f"{spec.id}: unsafe file path {file.path!r}")
            if file.size <= 0:
                raise ValueError(f"{spec.id}: bad size for {file.path}")
            if not _SHA256_RE.fullmatch(file.sha256):
                raise ValueError(f"{spec.id}: bad sha256 for {file.path}")

    defaults = [spec for spec in MODEL_CATALOG if spec.default]
    if len(defaults) != 1:
        raise ValueError(
            f"Expected exactly one default embedder, found {len(defaults)}"
        )


validate_catalog()
