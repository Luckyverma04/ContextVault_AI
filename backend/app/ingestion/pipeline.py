"""Ingest files: detect -> safety checks -> dedupe -> extract -> chunk -> embed -> merge.

Supported: TXT, PDF (text), DOCX (text), CSV, XLSX, MP3/WAV audio and MP4/MOV/MKV/WEBM video.

Rules (approved architecture):
  * New files are MERGED into the existing index; nothing is replaced because of its filename.
  * Identity is `file_id` / `root_file_id`; SHA-256 is used only to spot identical content.
  * One bad file never stops the others; every outcome is recorded.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from app.core.config import Settings
from app.ingestion.chunker import chunk_units
from app.ingestion.detect import detect_type
from app.ingestion.extractors import ExtractionContext, get_extractor, run_extractor
from app.ingestion.models import (
    Chunk, ErrorCode, FileNode, FileStatus, IngestionError, new_file_id, record_kind,
)
from app.ingestion.safety import SafetyLimits, check_file_size, sha256_file
from app.storage.base import Store

log = logging.getLogger(__name__)

EmbedFn = Callable[[list[str], Settings], np.ndarray]

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def display_name(name: str) -> str:
    """File name as shown/stored in titles: control characters removed so a hostile name cannot
    inject terminal escape sequences or fake extra lines into CLI output."""
    return _CONTROL_CHARS.sub("", name).strip() or "file"


_EXT_HINT = {
    ".txt": "txt", ".md": "txt", ".pdf": "pdf", ".docx": "docx",
    ".csv": "csv", ".tsv": "csv", ".xlsx": "xlsx",
    ".mp3": "mp3", ".wav": "wav", ".mp4": "mp4", ".mov": "mov", ".mkv": "mkv", ".webm": "webm",
}

SUPPORTED_SUMMARY = "TXT, PDF (text), DOCX (text), CSV, XLSX, MP3/WAV audio, MP4/MOV/MKV/WEBM video"

_UNSUPPORTED_DETAIL = {
    "ole": "This is a legacy Office file (.doc/.xls/.ppt) or a password-protected workbook; re-save it as .docx/.xlsx without a password.",
}


@dataclass
class IngestOutcome:
    path: Path
    status: FileStatus
    file_id: Optional[str] = None
    chunks: int = 0
    message: str = ""
    error_code: Optional[ErrorCode] = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class IngestReport:
    outcomes: list[IngestOutcome] = field(default_factory=list)

    def count(self, status: FileStatus) -> int:
        return sum(1 for o in self.outcomes if o.status == status)

    @property
    def total_chunks(self) -> int:
        return sum(o.chunks for o in self.outcomes)

    @property
    def has_failures(self) -> bool:
        return self.count(FileStatus.FAILED) > 0


def expand_inputs(paths: Iterable[Path], limits: SafetyLimits) -> list[Path]:
    """Files as given; directories are walked recursively (symlinks and hidden entries skipped).
    A directory yielding more than `max_files_per_root` files is rejected as a safety measure."""
    result: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            found = sorted(
                p for p in path.rglob("*")
                if p.is_file() and not p.is_symlink()
                and not any(part.startswith(".") for part in p.relative_to(path).parts)
            )
            if len(found) > limits.max_files_per_root:
                raise IngestionError(
                    ErrorCode.LIMIT_EXCEEDED,
                    f"{path} contains {len(found)} files; the limit is {limits.max_files_per_root}. Ingest a subfolder.",
                )
            result.extend(found)
        else:
            result.append(path)
    return result


def _node(path: Path, root_id: str, source_type: str, size: int, sha: str, status: FileStatus, **kw) -> FileNode:
    return FileNode(
        file_id=root_id, root_file_id=root_id, name=display_name(path.name), source_path=str(path.resolve()),
        source_type=source_type, size_bytes=size, sha256=sha, status=status, **kw,
    )


ProgressFn = Callable[[str, int, str], None]


def _embed_deduped(
    texts: Sequence[str],
    settings: Settings,
    embed_fn: EmbedFn,
    on_progress: Optional[ProgressFn] = None,
) -> np.ndarray:
    """Embed texts while deduplicating identical chunks within the document and reporting progress."""
    unique_texts: list[str] = []
    seen: dict[str, int] = {}
    mapping: list[int] = []
    for t in texts:
        idx = seen.get(t)
        if idx is None:
            idx = len(unique_texts)
            seen[t] = idx
            unique_texts.append(t)
        mapping.append(idx)

    if on_progress is None:
        unique_vectors = np.asarray(embed_fn(unique_texts, settings), dtype=np.float32)
    else:
        total = len(unique_texts)
        step = max(1, settings.embed_batch_size * max(1, settings.embed_concurrency))
        parts: list[np.ndarray] = []
        done = 0
        for offset in range(0, total, step):
            batch = unique_texts[offset : offset + step]
            pct = 55 + int(35 * (done / max(1, total)))
            on_progress("embedding", pct, f"Embedding chunks ({done}/{total})...")
            arr = np.asarray(embed_fn(batch, settings), dtype=np.float32)
            parts.append(arr)
            done += len(batch)
        unique_vectors = np.vstack(parts) if len(parts) > 1 else parts[0]
        on_progress("embedding", 92, f"Embedded {total} unique chunks")

    if len(unique_vectors) != len(unique_texts):
        raise ValueError("Embedding count does not match unique chunk count.")
    if len(unique_texts) == len(texts):
        return unique_vectors
    return unique_vectors[mapping]


def ingest_file(
    path: Path, settings: Settings, embed_fn: EmbedFn, store: Store, limits: SafetyLimits,
    *, on_progress: Optional[ProgressFn] = None,
    media_checkpoint: dict | None = None,
    save_media_checkpoint: Callable[[dict], None] | None = None,
) -> IngestOutcome:
    """Ingest one file into `store` and report what happened."""
    file_id = new_file_id()
    source_type, size, sha = "unknown", 0, ""

    def fail(error: IngestionError, status: FileStatus = FileStatus.FAILED) -> IngestOutcome:
        store.record_failure(_node(path, file_id, source_type, size, sha, status,
                                   error_code=error.code, error_message=error.message))
        return IngestOutcome(path, status, file_id, message=error.message, error_code=error.code)

    if not path.is_file():
        # Nothing to hash or record: report only.
        err = IngestionError(ErrorCode.NOT_FOUND, f"File not found: {path}")
        return IngestOutcome(path, FileStatus.FAILED, message=err.message, error_code=err.code)

    try:
        if on_progress:
            on_progress("hashing", 25, f"Verifying {path.name}...")
        size = path.stat().st_size
        check_file_size(size, limits)
        sha = sha256_file(path)
        source_type = detect_type(path)
    except IngestionError as exc:
        return fail(exc)
    except OSError as exc:
        return fail(IngestionError(ErrorCode.EXTRACTION_FAILED, f"Cannot read file: {exc.strerror or exc}"))

    if source_type == "empty":
        return fail(IngestionError(ErrorCode.EMPTY_FILE, "The file is empty."))

    existing = store.find_duplicate(sha)
    if existing is not None:
        msg = f"Identical content is already indexed as '{existing.name}'."
        if on_progress:
            on_progress("ready", 100, msg)
        return IngestOutcome(path, FileStatus.DUPLICATE, existing.file_id, message=msg)

    extractor = get_extractor(source_type)
    if extractor is None:
        detail = _UNSUPPORTED_DETAIL.get(source_type, "")
        return fail(IngestionError(
            ErrorCode.UNSUPPORTED_TYPE,
            f"Unsupported file type '{source_type}'. Supported now: {SUPPORTED_SUMMARY}." + (f" {detail}" if detail else ""),
        ), FileStatus.SKIPPED)

    warnings: list[str] = []
    hinted = _EXT_HINT.get(path.suffix.lower())
    if hinted and hinted != source_type:
        warnings.append(f"Extension '{path.suffix}' does not match the content; treated as {source_type}.")

    try:
        if on_progress:
            on_progress("extracting", 35, f"Extracting content from {path.name}...")
        result = run_extractor(
            source_type, path, limits,
            ExtractionContext(
                settings=settings, sha256=sha,
                media_checkpoint=media_checkpoint,
                save_media_checkpoint=save_media_checkpoint,
            ),
        )
        warnings.extend(result.warnings)
        if result.chunks is not None:  # the extractor chose its own boundaries (rows, timestamps)
            pieces = result.chunks
        else:
            pieces = chunk_units(result.units, settings.chunk_target_chars, settings.chunk_overlap_chars)
        if not pieces:
            raise IngestionError(ErrorCode.EMPTY_CONTENT, "No text to index.")
        kind = record_kind(source_type)
        chunks = [
            Chunk(file_id=file_id, root_file_id=file_id, source_type=kind, title=display_name(path.name),
                  text=text, locator=locator, ordinal=i)
            for i, (text, locator) in enumerate(pieces)
        ]
        if on_progress:
            on_progress("chunking", 52, f"Created {len(chunks)} searchable chunks")
    except IngestionError as exc:
        return fail(exc)
    except Exception as exc:  # last line of defence: a parser bug must not abort the batch
        log.exception("Unexpected extraction error for %s", path)
        return fail(IngestionError(ErrorCode.EXTRACTION_FAILED, f"Unexpected error: {type(exc).__name__}: {exc}"))

    try:
        vectors = _embed_deduped([c.text for c in chunks], settings, embed_fn, on_progress=on_progress)
        if on_progress:
            on_progress("saving", 96, f"Saving {len(chunks)} chunks to database...")
        store.add_file(
            _node(path, file_id, source_type, size, sha, FileStatus.INDEXED,
                  chunk_count=len(chunks), warnings=warnings),
            chunks, vectors,
        )
    except Exception as exc:
        return fail(IngestionError(ErrorCode.EMBEDDING_FAILED, f"Embedding failed: {exc}"))

    if on_progress:
        on_progress("ready", 100, f"Indexed {len(chunks)} chunks")
    return IngestOutcome(path, FileStatus.INDEXED, file_id, chunks=len(chunks), warnings=warnings)


def ingest_paths(
    paths: Sequence[Path], settings: Settings, embed_fn: EmbedFn, *, save: bool = True,
    store: Optional[Store] = None, on_progress: Optional[ProgressFn] = None,
    media_checkpoint: dict | None = None,
    save_media_checkpoint: Callable[[dict], None] | None = None,
) -> IngestReport:
    """Ingest files/folders into the configured store (the file backend unless `store` is given).
    Completed work is persisted even if a later file raises (e.g. Ctrl+C)."""
    limits = SafetyLimits.from_settings(settings)
    files = expand_inputs(paths, limits)
    owns_store = store is None
    if store is None:
        from app.storage.factory import get_store

        store = get_store(settings)
    try:
        store.begin_ingest()

        report = IngestReport()
        try:
            for path in files:
                report.outcomes.append(
                    ingest_file(
                        path, settings, embed_fn, store, limits,
                        on_progress=on_progress,
                        media_checkpoint=media_checkpoint,
                        save_media_checkpoint=save_media_checkpoint,
                    )
                )
        finally:
            if save:
                store.flush()
    finally:
        if owns_store:  # a store passed in by the caller stays open for the caller to use
            store.close()
    return report
