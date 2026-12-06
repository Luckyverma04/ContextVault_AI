
"""pgvector similarity search for `ask` (Stage 3).

PostgreSQL search includes legacy chunks without a file_id. Their record shape
is preserved by `search_record` so imported video history remains searchable.
"""
from __future__ import annotations

import logging
from typing import Any, Optional
import uuid

import numpy as np
from sqlalchemy import distinct, func, or_, select, text

from app.db import models as m
from app.db.vectors import EmbeddingDimensionError, validate_embedding
from app.services.index_store import normalise
from app.services.retrieval import Hit
from app.storage.base import StorageError
from app.storage.textmatch import LIKE_ESCAPE, escape_like

log = logging.getLogger(__name__)

HNSW_DEFAULT_EF_SEARCH = 40
HNSW_MAX_EF_SEARCH = 1000


def source_condition(source: str):
    """Match title substring or file_id prefix, case-insensitively."""
    needle = source.strip()
    pattern = escape_like(needle)
    return or_(
        m.Chunk.title.ilike(f"%{pattern}%", escape=LIKE_ESCAPE),
        m.Chunk.file_id.ilike(f"{pattern}%", escape=LIKE_ESCAPE),
    )

def search_record(row: m.Chunk) -> dict[str, Any]:
    """Return the index-record dict expected by answer_question."""
    if row.file_id is None:
        return {
            "chunk_id": row.chunk_id if row.chunk_id is not None else row.id,
            "title": row.title,
            "number": row.number,
            "start": row.start,
            "end": row.end,
            "text": row.text,
        }
    return row.to_record()


class PgSearchIndex:
    """Duck-typed stand-in for Index, backed by PostgreSQL."""

    def __init__(self, store: Any, source: Optional[str], total: int, owner_id: Optional[uuid.UUID], include_unowned: bool):
        self._store = store
        self.source = source
        self._total = total
        self.owner_id = owner_id
        self.include_unowned = include_unowned

    def __len__(self) -> int:
        return self._total

    @classmethod
    def open(
        cls,
        store: Any,
        source: Optional[str],
        *,
        owner_id: Optional[uuid.UUID] = None,
        include_unowned: bool = False,
    ) -> "PgSearchIndex":
        """Verify the database is usable and has searchable chunks."""
        store.ensure_ready()
        titles: list[str] = []
        with store.transaction("opening the search index") as s:
            store._check_single_model(s)

            base_query = (
                select(func.count())
                .select_from(m.Chunk)
                .join(
                    m.ChunkEmbedding,
                    m.ChunkEmbedding.chunk_pk == m.Chunk.id,
                )
            )
            if owner_id is not None:
                base_query = base_query.where(m.Chunk.owner_id == owner_id)
            elif not include_unowned:
                # Legacy callers retain their existing all-data behavior by omitting the filter.
                pass

            total_all = s.execute(base_query).scalar_one()

            if source:
                if source.strip():
                    condition = source_condition(source)
                    total = s.execute(base_query.where(condition)).scalar_one()

                    if total == 0:
                        titles_query = (
                            select(distinct(m.Chunk.title))
                            .join(
                                m.ChunkEmbedding,
                                m.ChunkEmbedding.chunk_pk == m.Chunk.id,
                            )
                            .order_by(m.Chunk.title)
                            .limit(11)
                        )
                        if owner_id is not None:
                            # Never list other users' file names in an error message.
                            titles_query = titles_query.where(m.Chunk.owner_id == owner_id)
                        titles = list(s.execute(titles_query).scalars())
                else:
                    total = 0
            else:
                total = total_all

        if total_all == 0:
            raise StorageError(
                "The PostgreSQL database has no indexed chunks yet. "
                "Add data with `python -m app.cli ingest <files>`, "
                "`python -m app.cli embed`, or "
                "`python -m app.cli import-index`."
            )

        if source and total == 0:
            shown = ", ".join(titles[:10]) + (
                " ..." if len(titles) > 10 else ""
            )
            raise ValueError(
                f"No indexed file matches '{source}'. "
                f"Available: {shown or 'none'}"
            )

        return cls(
            store,
            source if source and source.strip() else None,
            total,
            owner_id,
            include_unowned,
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        min_score: float,
    ) -> list[Hit]:
        if top_k <= 0:
            return []

        query = validate_embedding(query_vector)
        raw = np.asarray(query, dtype=np.float32)

        if float(np.linalg.norm(raw)) == 0.0:
            raise EmbeddingDimensionError(
                "The query embedding is all zeros; cosine similarity is undefined."
            )

        unit = normalise(raw).tolist()
        distance = m.ChunkEmbedding.embedding.cosine_distance(
            unit
        ).label("distance")

        stmt = (
            select(m.Chunk, distance)
            .join(
                m.ChunkEmbedding,
                m.ChunkEmbedding.chunk_pk == m.Chunk.id,
            )
            .order_by(distance, m.Chunk.id)
            .limit(top_k)
        )

        # An approximate HNSW scan applies the owner/source filter AFTER it has picked its ef_search
        # nearest rows, so other users' chunks can crowd a small vault out of its own results and
        # return too few (or no) hits. Filtered searches therefore use an exact scan.
        exact = bool(self.source) or self.owner_id is not None or top_k > HNSW_MAX_EF_SEARCH

        if self.source:
            stmt = stmt.where(source_condition(self.source))
        if self.owner_id is not None:
            stmt = stmt.where(m.Chunk.owner_id == self.owner_id)

        with self._store.transaction("searching") as s:
            self._store._check_single_model(s)

            if exact:
                s.execute(text("SET LOCAL enable_indexscan = off"))
            elif top_k > HNSW_DEFAULT_EF_SEARCH:
                s.execute(
                    text("SELECT set_config('hnsw.ef_search', :v, true)"),
                    {"v": str(top_k)},
                )

            rows = s.execute(stmt).all()

            hits = [
                Hit(
                    score=float(1.0 - dist),
                    record=search_record(chunk),
                )
                for chunk, dist in rows
            ]

        return [hit for hit in hits if hit.score >= min_score]
