"""PostgreSQL + pgvector backend, built on the Phase 3 Part 1 models (`app.db.models`).

Stage 2 (this file): the ingestion WRITE path. Search and `embed` arrive in later stages and, until
then, fail with a clear message; nothing ever falls back to the file backend.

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

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db import models as m
from app.db.health import check_database, scrub
from app.db.session import create_db_engine
from app.db.vectors import EmbeddingDimensionError, validate_embedding
from app.ingestion.models import Chunk, FileNode, FileStatus
from app.services.index_store import Index, normalise
from app.storage.base import StorageError, StorageNotAvailableError, Store

log = logging.getLogger(__name__)


class PostgresStore(Store):
    backend_name = "postgres"

    def __init__(self, settings: Settings, engine: Optional[Any] = None):
        """`engine` is for tests (a throw-away schema); normally it is built from `DATABASE_URL`."""
        self.settings = settings
        self._owns_engine = engine is None
        self.engine = engine if engine is not None else create_db_engine(settings)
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

    # ---- ingestion ---------------------------------------------------------------------
    def begin_ingest(self) -> None:
        self._ensure_ready()

    def find_duplicate(self, sha256: str) -> Optional[FileNode]:
        self._ensure_ready()
        with self._db("looking up duplicate content") as s:
            doc = s.execute(
                select(m.Document)
                .where(m.Document.sha256 == sha256, m.Document.status == FileStatus.INDEXED.value)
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
            s.add(m.Document.from_dict(node.to_dict()))
            s.flush()  # the document must exist before its chunks (foreign key)
            for chunk, vector in zip(chunks, unit):
                row = m.Chunk.from_record(chunk.to_record(chunk.ordinal))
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
            s.add(m.Document.from_dict(node.to_dict()))

    def flush(self) -> None:
        """Nothing is buffered: every operation has already committed."""

    # ---- later stages ------------------------------------------------------------------
    def open_search(self, source: Optional[str] = None) -> Any:
        raise StorageNotAvailableError("Searching PostgreSQL is not implemented yet (Stage 3).")

    def replace_video_chunks(self, build: Callable[[], Index]) -> tuple[int, int]:
        raise StorageNotAvailableError("`embed` on PostgreSQL is not implemented yet (Stage 5).")

    def close(self) -> None:
        if self._owns_engine:
            self.engine.dispose()
