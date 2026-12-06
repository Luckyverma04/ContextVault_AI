"""PostgreSQL + pgvector backend, built on the Phase 3 Part 1 models (`app.db.models`).

Stage 2: the ingestion WRITE path. Stage 3: pgvector search for `ask` (`open_search`, see
`pg_search.py`). Stage 4: idempotent import of a legacy index (`import_legacy_index`). Stage 5: video
chunk replacement for `embed` (`replace_video_chunks`). Nothing ever falls back to the file backend.

Transactions: every public operation is one transaction. Storing a file writes its `documents`
row, all its `chunks` and all their `chunk_embeddings` together or not at all. Database errors are
re-raised as `StorageError` carrying only the first line of the driver message with any password
scrubbed.

Embeddings must be exactly 1024-d (bge-m3) and finite; they are stored unit-length, like the file
backend, so cosine ranking is identical. The embedding model name is stored per row, and a store
refuses to mix models.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Sequence
import uuid

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db import models as m
from app.db.health import check_database, scrub
from app.db.session import create_db_engine
from app.db.vectors import EmbeddingDimensionError, validate_embedding
from app.ingestion.models import Chunk, FileNode, FileStatus
from app.services.index_store import Index, normalise
from app.storage.base import StorageError, Store
from app.storage.legacy_import import ImportReport, LegacyData, legacy_chunk_keys

log = logging.getLogger(__name__)


class PostgresStore(Store):
    backend_name = "postgres"

    def __init__(self, settings: Settings, engine: Optional[Any] = None, owner_id: Optional[uuid.UUID] = None):
        """`engine` is for tests (a throw-away schema); normally it is built from `DATABASE_URL`."""
        self.settings = settings
        self._owns_engine = engine is None
        self.engine = engine if engine is not None else create_db_engine(settings)
        self.owner_id = owner_id
        self._factory: sessionmaker[Session] = sessionmaker(bind=self.engine, expire_on_commit=False)
        self._ready = False

    # ---- helpers -----------------------------------------------------------------------
    @property
    def location(self) -> str:
        return f"PostgreSQL ({self.engine.url.render_as_string(hide_password=True)})"

    def _safe(self, exc: BaseException) -> str:
        """First line of a driver error with the password removed."""
        raw = str(getattr(exc, "orig", None) or exc).strip()
        first = raw.splitlines()[0] if raw else type(exc).__name__
        return scrub(first, self.engine.url.render_as_string(hide_password=False))

    @contextmanager
    def _db(self, action: str) -> Iterator[Session]:
        """One transaction: commit on success, roll back on any error."""
        session = self._factory()
        try:
            yield session
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            raise StorageError(f"PostgreSQL error while {action}: {self._safe(exc)}") from None
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    @contextmanager
    def transaction(self, action: str) -> Iterator[Session]:
        """Public: run one database transaction (commit on success, roll back on error).

        Database errors are re-raised as `StorageError`; `action` is used in that message.
        """
        with self._db(action) as session:
            yield session

    def ensure_ready(self) -> None:
        """Public: raise `StorageError` unless the database is reachable, has pgvector and is migrated."""
        self._ensure_ready()

    def _ensure_ready(self) -> None:
        """Connection, pgvector extension and an up-to-date schema; otherwise say how to fix it."""
        if self._ready:
            return
        report = check_database(self.engine)
        if not report.ok:
            problems = list(report.errors)
            if report.connected and not report.pgvector_installed:
                problems.append("the pgvector extension is not installed")
            if report.missing_tables:
                problems.append("missing tables: " + ", ".join(report.missing_tables))
            if report.connected and report.current_revision != report.head_revision:
                problems.append(
                    f"schema revision is {report.current_revision or 'none'}, expected {report.head_revision}"
                )
            raise StorageError(
                "PostgreSQL storage is not ready (" + "; ".join(problems or ["unknown problem"])
                + "). Run: python -m app.db init"
            )
        self._ready = True

    def _check_model(self, session: Session) -> None:
        """Refuse to mix embedding models in one database."""
        stored = session.execute(
            select(m.ChunkEmbedding.model).where(m.ChunkEmbedding.model.is_not(None)).limit(1)
        ).scalar_one_or_none()
        if stored is not None and stored != self.settings.embed_model:
            raise StorageError(
                f"This database holds embeddings from model '{stored}' but EMBED_MODEL is "
                f"'{self.settings.embed_model}'. All chunks must use the same embedding model."
            )

    def _check_single_model(self, session: Session, kept_only: bool = False) -> None:
        """Refuse when ANY stored embedding came from a different model than EMBED_MODEL.

        Stricter than `_check_model` (which looks at one row): searching or re-embedding against
        mixed models would silently compare vectors from different spaces. `kept_only` looks only
        at chunks that belong to ingested files, i.e. the ones `embed` leaves in place.
        """
        stmt = select(m.ChunkEmbedding.model).where(
            m.ChunkEmbedding.model.is_not(None), m.ChunkEmbedding.model != self.settings.embed_model
        )
        if kept_only:
            stmt = stmt.join(m.Chunk, m.Chunk.id == m.ChunkEmbedding.chunk_pk).where(m.Chunk.file_id.is_not(None))
        stored = session.execute(stmt.limit(1)).scalar_one_or_none()
        if stored is not None:
            raise StorageError(
                f"This database holds embeddings from model '{stored}' but EMBED_MODEL is "
                f"'{self.settings.embed_model}'. All chunks must use the same embedding model."
            )

    def _unit_vectors(self, vectors: Any, expected_rows: int) -> np.ndarray:
        """Validated, unit-length float32 vectors (1024-d, finite, non-zero), or raise before any write."""
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or len(array) != expected_rows:
            raise ValueError("Number of chunks and embeddings differ.")
        for raw in array:
            validate_embedding(raw)
        if (np.linalg.norm(array, axis=1) == 0).any():
            raise EmbeddingDimensionError("Embedding is all zeros; cosine similarity is undefined.")
        return normalise(array)

    # ---- ingestion ---------------------------------------------------------------------
    def begin_ingest(self) -> None:
        self._ensure_ready()

    def find_duplicate(self, sha256: str) -> Optional[FileNode]:
        self._ensure_ready()
        with self._db("looking up duplicate content") as s:
            # Duplicates are per owner: one user's upload must never be reported (or reused) as a
            # duplicate of another user's file. Without an owner (CLI) only unowned files count.
            owner_filter = (
                m.Document.owner_id == self.owner_id if self.owner_id is not None else m.Document.owner_id.is_(None)
            )
            doc = s.execute(
                select(m.Document)
                .where(m.Document.sha256 == sha256, m.Document.status == FileStatus.INDEXED.value, owner_filter)
                .order_by(m.Document.ingested_at)
                .limit(1)
            ).scalar_one_or_none()
            return FileNode.from_dict(doc.to_dict()) if doc is not None else None

    def add_file(self, node: FileNode, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if node.status != FileStatus.INDEXED:
            raise ValueError("add_file stores indexed files only; use record_failure for failures.")
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError("Number of chunks and embeddings differ.")
        if not len(chunks):
            raise ValueError("An indexed file needs at least one chunk.")
        for raw in vectors:
            validate_embedding(raw)  # exactly 1024 dimensions, finite
        if (np.linalg.norm(vectors, axis=1) == 0).any():
            raise EmbeddingDimensionError("Embedding is all zeros; cosine similarity is undefined.")
        unit = normalise(vectors)

        self._ensure_ready()
        with self._db("storing a file") as s:
            self._check_model(s)
            document = m.Document.from_dict(node.to_dict())
            document.owner_id = self.owner_id
            s.add(document)
            s.flush()  # the document must exist before its chunks (foreign key)
            for chunk, vector in zip(chunks, unit):
                row = m.Chunk.from_record(chunk.to_record(chunk.ordinal))
                row.owner_id = self.owner_id
                row.embedding = m.ChunkEmbedding(embedding=vector.tolist(), model=self.settings.embed_model)
                s.add(row)

    def record_failure(self, node: FileNode) -> None:
        if node.status not in (FileStatus.FAILED, FileStatus.SKIPPED):
            raise ValueError("record_failure stores failed or skipped files only.")
        self._ensure_ready()
        with self._db("recording a failed file") as s:
            # Same rule as the JSON manifest: a new failed/skipped attempt for the same path and
            # content replaces the previous one. Indexed files are never touched.
            s.execute(
                delete(m.Document).where(
                    m.Document.status.in_([FileStatus.FAILED.value, FileStatus.SKIPPED.value]),
                    m.Document.sha256 == node.sha256,
                    m.Document.source_path == node.source_path,
                )
            )
            document = m.Document.from_dict(node.to_dict())
            document.owner_id = self.owner_id
            s.add(document)

    def flush(self) -> None:
        """Nothing is buffered: every operation has already committed."""

    # ---- search (Stage 3) -------------------------------------------------------------------
    def open_search(
        self,
        source: Optional[str] = None,
        *,
        owner_id: Optional[uuid.UUID] = None,
        include_unowned: bool = False,
    ) -> Any:
        from app.storage.pg_search import PgSearchIndex  # lazy: keeps module import light

        return PgSearchIndex.open(self, source, owner_id=owner_id, include_unowned=include_unowned)

    # ---- legacy video embedding (Stage 5) ---------------------------------------------------
    def replace_video_chunks(self, build: Callable[[], Index]) -> tuple[int, int]:
        """Replace the legacy video chunks (rows without a `file_id`) with `build()`'s result.

        Chunks of ingested files, including uploaded audio/video, are never touched. The database is
        checked BEFORE `build()` runs (it is slow, it calls Ollama), and the new vectors are fully
        validated before the transaction starts. Delete + insert then happen in ONE transaction, so
        any failure leaves the previous video chunks exactly as they were. Returns
        (video_chunks, kept_document_chunks).
        """
        self._ensure_ready()
        with self._db("checking existing embeddings") as s:
            self._check_single_model(s, kept_only=True)

        index = build()
        records = list(index.records)
        if not records:
            raise ValueError("No transcript text found to index.")
        unit = self._unit_vectors(index.embeddings, len(records))
        keys = legacy_chunk_keys(records)

        with self._db("replacing video chunks") as s:
            self._check_single_model(s, kept_only=True)  # state may have changed while embedding
            # The embedding rows go with them: chunk_embeddings.chunk_pk is ON DELETE CASCADE.
            s.execute(delete(m.Chunk).where(m.Chunk.file_id.is_(None)))
            kept = s.execute(
                select(func.count()).select_from(m.Chunk).where(m.Chunk.file_id.is_not(None))
            ).scalar_one()
            for record, vector, key in zip(records, unit, keys):
                s.add(self._chunk_row({**record, "chunk_key": key}, vector))
        return len(records), int(kept)

    def _chunk_row(self, record: dict, vector: np.ndarray) -> m.Chunk:
        row = m.Chunk.from_record(record)
        row.embedding = m.ChunkEmbedding(embedding=vector.tolist(), model=self.settings.embed_model)
        return row

    # ---- legacy index import (Stage 4) ------------------------------------------------------
    def import_legacy_index(self, data: LegacyData, dry_run: bool = False) -> ImportReport:
        """Import a validated legacy index. Idempotent: a document is matched by `file_id` and a chunk
        by `chunk_key`; anything already present is left untouched. Identical content that is already
        indexed under another `file_id` is skipped, not duplicated. All inserts share one transaction,
        so a failure imports nothing. `dry_run` only reads the database."""
        self._ensure_ready()
        report = ImportReport(
            dry_run=dry_run, records_in_file=data.records_in_file, invalid_count=data.invalid_count,
            warnings=list(data.warnings),
        )
        if data.invalid:
            shown = "; ".join(data.invalid)
            more = data.invalid_count - len(data.invalid)
            report.warnings.append(f"skipped invalid chunk(s): {shown}" + (f"; and {more} more" if more > 0 else ""))

        with self._db("importing the legacy index") as s:
            self._check_single_model(s)

            doc_ids = [d.file_id for d in data.documents]
            existing_docs = self._existing(s, m.Document.file_id, doc_ids)
            indexed_hashes = {
                sha: fid for sha, fid in s.execute(
                    select(m.Document.sha256, m.Document.file_id).where(
                        m.Document.status == FileStatus.INDEXED.value,
                        m.Document.sha256.in_(sorted({d.sha256 for d in data.documents if d.sha256}) or [""]),
                    )
                )
            }

            accepted: set[str] = set(existing_docs)   # file_ids chunks may attach to
            new_docs: list[m.Document] = []
            for node in data.documents:  # parents first
                if node.file_id in existing_docs:
                    report.documents_existing += 1
                    continue
                if node.status == FileStatus.INDEXED and node.sha256 and node.sha256 in indexed_hashes:
                    report.documents_skipped += 1
                    report.warnings.append(
                        f"'{node.name}' has the same content as an already indexed file; skipped."
                    )
                    continue
                if node.parent_file_id and node.parent_file_id not in accepted:
                    report.documents_skipped += 1
                    report.warnings.append(f"'{node.name}': its parent file is not available; skipped.")
                    continue
                accepted.add(node.file_id)
                if node.status == FileStatus.INDEXED and node.sha256:
                    indexed_hashes[node.sha256] = node.file_id  # later duplicates inside this import
                report.documents_new += 1
                if node.file_id in data.reconstructed:
                    report.documents_reconstructed += 1
                new_docs.append(m.Document.from_dict(node.to_dict()))

            existing_keys = self._existing(s, m.Chunk.chunk_key, [c.key for c in data.chunks])
            new_rows: list[m.Chunk] = []
            for chunk in data.chunks:
                if chunk.file_id is not None and chunk.file_id not in accepted:
                    report.chunks_skipped += 1
                    continue
                if chunk.key in existing_keys:
                    report.chunks_existing += 1
                    continue
                report.chunks_new += 1
                if chunk.file_id is None:
                    report.video_chunks_new += 1
                new_rows.append(self._chunk_row(chunk.record, chunk.vector))

            if not dry_run:
                s.add_all(new_docs)
                s.flush()  # documents first: chunks reference them
                s.add_all(new_rows)
            else:
                s.rollback()  # nothing was added to this session; end the read transaction cleanly
        return report

    @staticmethod
    def _existing(session: Session, column: Any, values: Sequence[str], batch: int = 1000) -> set[str]:
        found: set[str] = set()
        for i in range(0, len(values), batch):
            part = list(values[i : i + batch])
            found.update(session.execute(select(column).where(column.in_(part))).scalars())
        return found

    def close(self) -> None:
        if self._owns_engine:
            self.engine.dispose()
