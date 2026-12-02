"""Build, save and load the searchable index (chunk records + unit-normalised embeddings).

This is a local file for now (`index.joblib`). Phase 3 replaces it with PostgreSQL + pgvector;
the rest of the code only depends on the `Index` shape, so that swap stays small.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import joblib
import numpy as np

from app.core.config import Settings
from app.services.chunking import merge_segments
from app.services.transcripts import Transcript

log = logging.getLogger(__name__)

EmbedFn = Callable[[list[str], Settings], np.ndarray]


@dataclass
class Index:
    records: list[dict]          # {"chunk_id", "title", "number", "start", "end", "text"}
    embeddings: np.ndarray       # (n, dim), each row unit length

    def __len__(self) -> int:
        return len(self.records)


def normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def build_index(transcripts: Sequence[Transcript], settings: Settings, embed_fn: EmbedFn) -> Index:
    records: list[dict] = []
    for transcript in transcripts:
        windows = merge_segments(
            transcript.segments, settings.chunk_target_seconds, settings.chunk_overlap_seconds
        )
        for window in windows:
            records.append(
                {
                    "chunk_id": len(records),
                    "title": transcript.title,
                    "number": transcript.number,
                    "start": window["start"],
                    "end": window["end"],
                    "text": window["text"],
                }
            )
    if not records:
        raise ValueError("No transcript text found to index.")
    log.info("Embedding %d chunks from %d videos...", len(records), len(transcripts))
    embeddings = normalise(embed_fn([r["text"] for r in records], settings))
    return Index(records=records, embeddings=embeddings)


def save_index(index: Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"records": index.records, "embeddings": index.embeddings}, path)


def load_index(path: Path) -> Index:
    if not path.is_file():
        raise FileNotFoundError(
            f"Index not found at {path}. Build it first with: python -m app.cli embed"
        )
    data = joblib.load(path)
    return Index(records=data["records"], embeddings=data["embeddings"])
