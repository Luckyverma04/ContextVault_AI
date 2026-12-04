"""Read a legacy `index.joblib` + `index.manifest.json` for import into PostgreSQL (Stage 4).

This module only READS the legacy files (never writes, moves or deletes them) and does not need
SQLAlchemy, so `import-index --dry-run` can validate a legacy index with no database packages.
The database half lives in `PostgresStore.import_legacy_index`.

Validation, in two tiers:
  * Structural problems abort the whole import with a clear message and nothing is written: the
    index is missing/unreadable/newer than this app, has no chunks, the embedding matrix does not
    line up with the records, or its vectors are not 1024-d (bge-m3).
  * Row-level problems skip just that chunk and are counted and reported: a record without a
    title or text, a missing/NaN/all-zero vector, or a key that repeats inside the file.

Legacy files do not record which embedding model produced the vectors. The vector size (1024) is
checked here; the model *name* stored with imported rows is the configured `EMBED_MODEL`, and the
database refuses to mix models. Importing a file that was built with a different 1024-d model is
therefore the one thing this cannot detect; see docs/DATABASE_SETUP.md.

Idempotency keys:
  * Records from `ingest` carry `chunk_key` (`<file_id>:<ordinal>`) and `file_id`; those are used as is.
  * Legacy video records have neither, so a content-derived key is assigned (`legacy:<hash>`).
    `embed` on PostgreSQL assigns the same keys, so import and embed never duplicate each other.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.db.vectors import EMBEDDING_DIM
from app.ingestion.manifest import Manifest
from app.ingestion.models import FileNode, FileStatus
from app.services.index_store import INDEX_VERSION, normalise

LEGACY_KEY_PREFIX = "legacy:"
_MAX_LISTED = 10          # how many individual problems are spelled out in a report
_UNIT_TOLERANCE = 0.01    # vectors this far from unit length are normalised and flagged


class LegacyImportError(RuntimeError):
    """The legacy files cannot be imported. Always explainable to the user; nothing was written."""


# ---- keys --------------------------------------------------------------------------------
def _legacy_digest(record: dict) -> str:
    payload = json.dumps(
        [
            str(record.get("title", "")),
            str(record.get("number", "")),
            round(float(record.get("start", 0.0)), 3),
            round(float(record.get("end", 0.0)), 3),
            str(record.get("text", "")),
        ],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def legacy_chunk_keys(records: list[dict]) -> list[str]:
    """Deterministic, content-derived `chunk_key` for each legacy video record.

    Independent of the record's position in the list, so re-importing a rebuilt index maps the same
    passage to the same key. Records that are identical in every field get `-1`, `-2` ... suffixes
    in order of appearance so the (unique) key never collides.
    """
    seen: dict[str, int] = {}
    keys: list[str] = []
    for record in records:
        digest = _legacy_digest(record)
        n = seen.get(digest, 0)
        seen[digest] = n + 1
        keys.append(f"{LEGACY_KEY_PREFIX}{digest}" + (f"-{n}" if n else ""))
    return keys


# ---- loaded data ---------------------------------------------------------------------------
@dataclass
class LegacyChunk:
    record: dict[str, Any]
    vector: np.ndarray        # float32, unit length, EMBEDDING_DIM
    key: str                  # unique chunk_key to store
    file_id: Optional[str]    # None = legacy video chunk


@dataclass
class LegacyData:
    index_path: Path
    manifest_path: Path
    index_version: int
    chunks: list[LegacyChunk]
    documents: list[FileNode]                       # manifest nodes + reconstructed ones, parents first
    reconstructed: set[str] = field(default_factory=set)   # file_ids rebuilt from the index only
    records_in_file: int = 0
    invalid: list[str] = field(default_factory=list)       # first few row-level problems
    invalid_count: int = 0
    manifest_found: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def video_chunks(self) -> int:
        return sum(1 for c in self.chunks if c.file_id is None)

    @property
    def document_chunks(self) -> int:
        return len(self.chunks) - self.video_chunks


@dataclass
class ImportReport:
    """What an import did (or, with `dry_run`, would do)."""

    dry_run: bool
    records_in_file: int = 0
    invalid_count: int = 0
    documents_new: int = 0
    documents_existing: int = 0
    documents_reconstructed: int = 0
    documents_skipped: int = 0
    chunks_new: int = 0
    chunks_existing: int = 0
    chunks_skipped: int = 0
    video_chunks_new: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary_lines(self) -> list[str]:
        verb = "would be added" if self.dry_run else "added"
        lines = [
            f"Legacy chunks read: {self.records_in_file}"
            + (f" ({self.invalid_count} invalid, skipped)" if self.invalid_count else ""),
            f"Documents: {self.documents_new} {verb}, {self.documents_existing} already present"
            + (f", {self.documents_skipped} skipped" if self.documents_skipped else "")
            + (f"; {self.documents_reconstructed} rebuilt from the index alone" if self.documents_reconstructed else ""),
            f"Chunks:    {self.chunks_new} {verb} ({self.video_chunks_new} video), {self.chunks_existing} already present"
            + (f", {self.chunks_skipped} skipped" if self.chunks_skipped else ""),
        ]
        lines.extend(f"warning: {w}" for w in self.warnings)
        if self.dry_run:
            lines.append("Dry run: nothing was written. Run again without --dry-run to import.")
        return lines


# ---- loading -------------------------------------------------------------------------------
def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _read_index_file(index_path: Path) -> tuple[list[dict], np.ndarray, int]:
    if not index_path.is_file():
        raise LegacyImportError(f"Legacy index not found at {index_path}. Nothing to import.")
    try:
        import joblib

        data = joblib.load(index_path)  # unpickles: only import index files you created yourself
    except Exception as exc:  # noqa: BLE001 - truncated, corrupt, wrong pickle protocol, ...
        raise LegacyImportError(
            f"{index_path} could not be read ({type(exc).__name__}: {_first_line(exc)}). It was not modified."
        ) from None
    if not isinstance(data, dict) or "records" not in data or "embeddings" not in data:
        raise LegacyImportError(f"{index_path} is not a ContextVault index (no 'records' / 'embeddings').")
    try:
        version = int(data.get("version", 1))
    except (TypeError, ValueError):
        raise LegacyImportError(f"{index_path} has an invalid version field.") from None
    if version > INDEX_VERSION:
        raise LegacyImportError(
            f"{index_path} was written by a newer ContextVault (index v{version}); please update the app."
        )
    records = data["records"]
    if not isinstance(records, list):
        raise LegacyImportError(f"{index_path}: 'records' is not a list.")
    try:
        vectors = np.asarray(data["embeddings"], dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise LegacyImportError(f"{index_path}: embeddings are not numeric ({_first_line(exc)}).") from None
    if not records or vectors.size == 0:
        raise LegacyImportError(f"{index_path} contains no chunks. Nothing to import.")
    if vectors.ndim != 2:
        raise LegacyImportError(f"{index_path}: embeddings must be a 2-D matrix, got shape {vectors.shape}.")
    if vectors.shape[0] != len(records):
        raise LegacyImportError(
            f"{index_path} is inconsistent: {len(records)} records but {vectors.shape[0]} embedding rows."
        )
    if vectors.shape[1] != EMBEDDING_DIM:
        raise LegacyImportError(
            f"{index_path} holds {vectors.shape[1]}-dimensional embeddings but PostgreSQL storage expects "
            f"{EMBEDDING_DIM} (bge-m3). It was built with a different embedding model; rebuild it with "
            "EMBED_MODEL=bge-m3 instead of importing it."
        )
    return records, vectors, version


def _record_problem(record: Any) -> Optional[str]:
    if not isinstance(record, dict):
        return "record is not an object"
    if not isinstance(record.get("title"), str) or not record["title"].strip():
        return "missing title"
    if not isinstance(record.get("text"), str) or not record["text"].strip():
        return "missing text"
    for key in ("start", "end"):
        try:
            if not math.isfinite(float(record.get(key, 0.0))):
                return f"{key} is not a finite number"
        except (TypeError, ValueError):
            return f"{key} is not a number"
    return None


def load_legacy(index_path: Path, manifest_path: Path) -> LegacyData:
    """Read, validate and normalise a legacy index and its manifest. Never writes anything."""
    records, vectors, version = _read_index_file(index_path)

    manifest = Manifest.load(manifest_path)  # ManifestError (a RuntimeError) if unreadable; file untouched
    manifest_found = manifest_path.is_file()

    data = LegacyData(
        index_path=index_path, manifest_path=manifest_path, index_version=version, chunks=[], documents=[],
        records_in_file=len(records), manifest_found=manifest_found,
    )

    def reject(position: int, reason: str) -> None:
        data.invalid_count += 1
        if len(data.invalid) < _MAX_LISTED:
            data.invalid.append(f"record {position}: {reason}")

    norms = np.linalg.norm(vectors, axis=1)
    legacy_records: list[tuple[int, dict]] = []
    ingested: list[tuple[int, dict]] = []
    for position, record in enumerate(records):
        problem = _record_problem(record)
        if problem is None and not np.isfinite(vectors[position]).all():
            problem = "embedding contains NaN or infinite values"
        if problem is None and norms[position] == 0:
            problem = "embedding is all zeros"
        if problem is not None:
            reject(position, problem)
            continue
        (ingested if record.get("file_id") else legacy_records).append((position, record))

    off_unit = int((np.abs(norms - 1.0) > _UNIT_TOLERANCE).sum())
    if off_unit:
        data.warnings.append(
            f"{off_unit} embedding(s) were not unit length; they are normalised on import."
        )
    unit = normalise(vectors)

    # Legacy video records: content-derived keys, in file order.
    keys = legacy_chunk_keys([r for _, r in legacy_records])
    for (position, record), key in zip(legacy_records, keys):
        data.chunks.append(LegacyChunk({**record, "chunk_key": key}, unit[position], key, None))

    # Records from `ingest`: their own chunk_key; derive one from file_id + order if it is missing.
    per_file: dict[str, int] = {}
    seen_keys: set[str] = set()
    for position, record in ingested:
        file_id = str(record["file_id"])
        n = per_file.get(file_id, 0)
        per_file[file_id] = n + 1
        key = str(record.get("chunk_key") or f"{file_id}:{n}")
        if key in seen_keys:
            reject(position, f"chunk_key {key!r} appears more than once in the file")
            continue
        seen_keys.add(key)
        data.chunks.append(LegacyChunk({**record, "chunk_key": key}, unit[position], key, file_id))

    if not data.chunks:
        raise LegacyImportError(f"{index_path} has no valid chunks to import ({data.invalid_count} invalid).")

    # Documents: every manifest node, plus a reconstructed one for any file the manifest lacks.
    nodes: dict[str, FileNode] = {n.file_id: n for n in manifest}
    chunk_totals: dict[str, int] = {}
    first_record: dict[str, dict] = {}
    for chunk in data.chunks:
        if chunk.file_id:
            chunk_totals[chunk.file_id] = chunk_totals.get(chunk.file_id, 0) + 1
            first_record.setdefault(chunk.file_id, chunk.record)
    for file_id, total in chunk_totals.items():
        node = nodes.get(file_id)
        if node is not None:
            if node.status == FileStatus.INDEXED and node.chunk_count != total:
                data.warnings.append(
                    f"'{node.name}': the manifest lists {node.chunk_count} chunk(s) but the index holds {total}."
                )
            continue
        rec = first_record[file_id]
        nodes[file_id] = FileNode(
            file_id=file_id, root_file_id=str(rec.get("root_file_id") or file_id), name=str(rec["title"]),
            source_path="", source_type=str(rec.get("source_type") or "unknown"), size_bytes=0, sha256="",
            status=FileStatus.INDEXED, chunk_count=total,
            warnings=["Reconstructed from the legacy index; no manifest entry was found."],
            ingested_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        )
        data.reconstructed.add(file_id)
    if data.reconstructed:
        data.warnings.append(
            f"{len(data.reconstructed)} file(s) have chunks but no manifest entry"
            + ("" if manifest_found else f" (no manifest at {manifest_path})")
            + "; their document records were rebuilt from the index (no content hash, so they cannot be "
            "matched as duplicates)."
        )
    data.documents = sorted(nodes.values(), key=lambda n: (n.depth, n.file_id))  # parents before children
    return data
