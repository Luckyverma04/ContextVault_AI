"""Build, save and load the searchable index (chunk records + unit-normalised embeddings).

This is a local file for now (`index.joblib`). Phase 3 replaces it with PostgreSQL + pgvector;
the rest of the code only depends on the `Index` shape, so that swap stays small.
"""
from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import joblib
import numpy as np

from app.core.config import Settings
from app.core.fsutil import replace_with_retry
from app.services.chunking import merge_segments
from app.services.transcripts import Transcript

log = logging.getLogger(__name__)

EmbedFn = Callable[[list[str], Settings], np.ndarray]

# v1: video-only records (no `version` key in the file). v2: adds the `version` key and allows
# generic records that also carry file_id / root_file_id / source_type / locator. Records keep
# every v1 key, so v1 files load unchanged and v1 readers still work on v2 files.
INDEX_VERSION = 2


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
    """Write atomically (temp file + replace) so an interrupted save cannot corrupt the index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        joblib.dump({"version": INDEX_VERSION, "records": index.records, "embeddings": index.embeddings}, tmp_name)
        replace_with_retry(tmp_name, str(path))
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def load_index(path: Path) -> Index:
    if not path.is_file():
        raise FileNotFoundError(
            f"Index not found at {path}. Build it first with: python -m app.cli embed"
        )
    data = joblib.load(path)
    version = data.get("version", 1)  # files written before Phase 2A have no version key
    if version > INDEX_VERSION:
        raise ValueError(
            f"{path} was written by a newer ContextVault (index v{version}); please update the app."
        )
    return Index(records=data["records"], embeddings=data["embeddings"])


def empty_index() -> Index:
    return Index(records=[], embeddings=np.zeros((0, 0), dtype=np.float32))


def append_records(index: Index, records: Sequence[dict], embeddings: np.ndarray) -> Index:
    """Return a new index with `records` merged in (existing entries are never touched).

    `chunk_id` is reassigned as the row position so it stays unique and dense.
    """
    embeddings = normalise(embeddings)
    if len(records) != len(embeddings):
        raise ValueError("Number of records and embeddings differ.")
    if not records:
        return index
    if len(index) and index.embeddings.shape[1] != embeddings.shape[1]:
        raise ValueError(
            f"Embedding size mismatch (index {index.embeddings.shape[1]}, new {embeddings.shape[1]}). "
            "Did the embedding model change? Rebuild the index with the same model."
        )
    start = len(index)
    merged = [dict(r, chunk_id=start + i) for i, r in enumerate(records)]
    stacked = embeddings if len(index) == 0 else np.vstack([index.embeddings, embeddings])
    return Index(records=list(index.records) + merged, embeddings=stacked)


def filter_index(index: Index, source: str) -> Index:
    """Keep only chunks whose title contains `source` (case-insensitive) or whose file_id starts
    with it. Raises ValueError listing the available titles when nothing matches."""
    needle = source.strip().lower()
    keep = [
        i for i, r in enumerate(index.records)
        if needle and (needle in str(r.get("title", "")).lower() or str(r.get("file_id", "")).startswith(needle))
    ]
    if not keep:
        titles = sorted({str(r.get("title", "")) for r in index.records})
        shown = ", ".join(titles[:10]) + (" ..." if len(titles) > 10 else "")
        raise ValueError(f"No indexed file matches '{source}'. Available: {shown or 'none'}")
    return Index(records=[index.records[i] for i in keep], embeddings=index.embeddings[keep])


def ingested_part(index: Index) -> Index:
    """Only the records created by `ingest` (they carry a file_id); legacy video records have none."""
    keep = [i for i, r in enumerate(index.records) if r.get("file_id")]
    if not keep:
        return empty_index()
    return Index(records=[index.records[i] for i in keep], embeddings=index.embeddings[keep])
