"""Folder ranking for CLIP-based fanart sorting.

The score for a folder is the mean cosine similarity of the *top N* closest
images in that folder (10 by default).  Averaging several images makes the
score robust: a large folder is not penalised for containing unrelated art,
and a folder with several similar images ranks above one lucky near-duplicate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class FolderMatch:
    """One folder's similarity to the current image."""

    folder: Path
    score: float
    best_image: Path | None
    best_score: float
    image_count: int


@dataclass(frozen=True, slots=True)
class ScanCoverage:
    """How much of the candidate corpus has been embedded so far."""

    embedded: int
    total: int
    complete: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ScanSnapshot:
    """A partial or final view of a background scan."""

    query: Path
    matches: tuple[FolderMatch, ...]
    coverage: ScanCoverage = field(
        default_factory=lambda: ScanCoverage(0, 0, False)
    )
    query_error: str | None = None


def rank_folders(
    query: np.ndarray,
    folder_images: Mapping[Path, Sequence[Path]],
    vectors: Mapping[Path, np.ndarray],
    *,
    top_folders: int = 3,
    top_images: int = 10,
) -> tuple[FolderMatch, ...]:
    """Rank *folder_images* against the *query* embedding.

    Only images present in *vectors* are considered.  Folders without any
    embedded images are skipped.  ``top_images`` controls how many of the
    closest images contribute to a folder's mean score.
    """

    query_vector = np.asarray(query, dtype=np.float32).reshape(-1)
    if query_vector.size == 0 or not np.all(np.isfinite(query_vector)):
        return ()
    if top_folders <= 0:
        return ()
    query_norm = float(np.linalg.norm(query_vector))
    if not np.isfinite(query_norm) or query_norm <= 0.0:
        return ()
    query_vector = query_vector / query_norm

    limit = max(1, int(top_images))
    matches: list[FolderMatch] = []

    for folder, images in folder_images.items():
        paths: list[Path] = []
        rows: list[np.ndarray] = []
        for path in images:
            vector = vectors.get(path)
            if vector is None:
                continue
            array = np.asarray(vector, dtype=np.float32).reshape(-1)
            if array.size != query_vector.size:
                continue
            if not np.all(np.isfinite(array)):
                continue
            norm = float(np.linalg.norm(array))
            if not np.isfinite(norm) or norm <= 0.0:
                continue
            paths.append(path)
            rows.append(array / norm)

        if not rows:
            continue

        matrix = np.stack(rows, axis=0)
        similarities = matrix @ query_vector
        count = min(limit, similarities.size)
        if count < similarities.size:
            indices = np.argpartition(similarities, -count)[-count:]
            top_scores = similarities[indices]
        else:
            top_scores = similarities
        score = float(np.mean(top_scores))
        best_position = int(np.argmax(similarities))
        matches.append(
            FolderMatch(
                folder=folder,
                score=score,
                best_image=paths[best_position],
                best_score=float(similarities[best_position]),
                image_count=len(paths),
            )
        )

    matches.sort(key=lambda match: (-match.score, match.folder.name.casefold()))
    return tuple(matches[: int(top_folders)])
