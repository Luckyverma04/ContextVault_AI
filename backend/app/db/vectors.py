"""Embedding size contract for PostgreSQL storage.

The database column is `vector(1024)` (bge-m3). The file backend has no fixed size, and the unit
tests use 256-dimensional fake embeddings, so the check lives here and only runs on the PostgreSQL
path; nothing in the file backend calls it.
"""
from __future__ import annotations

from typing import Any

import numpy as np

EMBEDDING_DIM = 1024


class EmbeddingDimensionError(ValueError):
    """An embedding does not have the size the PostgreSQL schema expects."""


def validate_embedding(values: Any, expected: int = EMBEDDING_DIM) -> list[float]:
    """Return `values` as a list of floats, or raise if it is not a finite 1-D vector of `expected`."""
    try:
        array = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingDimensionError(f"Embedding must be a sequence of numbers: {exc}") from exc
    if array.ndim != 1:
        raise EmbeddingDimensionError(f"Embedding must be 1-dimensional, got shape {array.shape}.")
    if array.shape[0] != expected:
        raise EmbeddingDimensionError(
            f"Embedding has {array.shape[0]} dimensions but PostgreSQL storage expects {expected} "
            "(bge-m3). Was a different embedding model used?"
        )
    if not np.isfinite(array).all():
        raise EmbeddingDimensionError("Embedding contains NaN or infinite values.")
    return array.tolist()
