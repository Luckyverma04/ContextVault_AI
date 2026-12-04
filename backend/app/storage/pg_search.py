"""pgvector similarity search for `ask` (Stage 3).

`PostgresStore.open_search()` returns a `PgSearchIndex`. `answer_question()` is unchanged: it embeds
the question and calls `retrieval.search(index, vector, top_k, min_score)`, which hands the work to
`PgSearchIndex.search()` and gets back the same `Hit(score, record)` list the file backend produces.

* Ranking is cosine similarity (`score = 1 - cosine_distance`). Stored vectors are unit length and
  the query is normalised, so scores match the file backend's dot products.
* `min_score` is applied exactly as the file backend does (`score >= min_score`), after ranking.
* `source` matches file names/titles case-insensitively as a literal substring (LIKE wildcards in
  the user's text are escaped) or a `file_id` prefix, like `index_store.filter_index`.
* With a `source` filter the query is exact (index scan disabled for that transaction). An
  approximate HNSW scan combined with a WHERE clause can return fewer rows than `top_k`; the filtered
  set is small, so an exact scan is cheap and always complete.
* Records have the shape `answer_question` reads. Legacy video chunks (no `file_id`) come back as
  the original six-key record, so citations show timestamps exactly as before.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from sqlalchemy import distinct, func, or_, select, text

from app.db import models as m
from app.db.vectors import EmbeddingDimensionError, validate_embedding
from app.services.index_store import normalise
from app.services.retrieval import Hit
from app.storage.base import StorageError
from app.storage.textmatch import LIKE_ESCAPE, escape_like

log = logging.getLogger(__name__)

HNSW_DEFAULT_EF_SEARCH = 40   # pgvector's default; the HNSW index cannot return more rows than this
HNSW_MAX_EF_SEARCH = 1000     # pgvector's upper limit for hnsw.ef_search


def source_condition(source: str):
    """SQL condition for `--source`: title contains it (case-insensitive) or file_id starts with it."""
    needle = source.strip()
    pattern = escape_like(needle)
    return or_(
        m.Chunk.title.ilike(f"%{pattern}%", escape=LIKE_ESCAPE),
        m.Chunk.file_id.ilike(f"{pattern}%", escape=LIKE_ESCAPE),
    )


def search_record(row: m.Chunk) -> dict[str, Any]:
    """The index-record dict for a chunk row (what `answer_question` and `_to_source` read)."""
    if row.file_id is None:  # legacy video chunk: the original six keys, no extended fields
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
    """Duck-typed stand-in for `Index`: `len()` and `.search()`, backed by PostgreSQL."""

    def __init__(self, store: Any, source: Optional[str], total: int):
        self._store = store
        self.source = source
        self._total = total

    def __len__(self) -> int:
        return self._total

    # ---- construction --------------------------------------------------------------------
    @classmethod
    def open(cls, store: Any, source: Optional[str]) -> "PgSearchIndex":
        """Verify the database is usable and has something to search; raises with an actionable message."""
        store._ensure_ready()
        condition = None
        total_all = 0
        titles: list[str] = []
        with store._db("opening the search index") as s:
            store._check_single_model(s)
            total_all = s.execute(
                select(func.count()).select_from(m.ChunkEmbedding)
            ).scalar_one()
            if total_all:
                if source:
                    if source.strip():
                        condition = source_condition(source)
                        total = s.execute(
                            select(func.count())
                            .select_from(m.Chunk)
                            .join(m.ChunkEmbedding, m.ChunkEmbedding.chunk_pk == m.Chunk.id)
                            .where(condition)
                        ).scalar_one()
                    else:
                        total = 0  # whitespace-only --source never matches, as with the file backend
                    if total == 0:
                        titles = list(s.execute(
                            select(distinct(m.Chunk.title)).order_by(m.Chunk.title).limit(11)
                        ).scalars())
                else:
                    total = total_all
            else:
                total = 0
        if total_all == 0:
            raise StorageError(
                "The PostgreSQL database has no indexed chunks yet. Add data with "
                "`python -m app.cli ingest <files>`, `python -m app.cli embed`, or "
                "`python -m app.cli import-index`."
            )
        if source and total == 0:
            shown = ", ".join(titles[:10]) + (" ..." if len(titles) > 10 else "")
            raise ValueError(f"No indexed file matches '{source}'. Available: {shown or 'none'}")
        return cls(store, source if source and source.strip() else None, total)

    # ---- search --------------------------------------------------------------------------
    def search(self, query_vector: np.ndarray, top_k: int, min_score: float) -> list[Hit]:
        if top_k <= 0:
            return []
        query = validate_embedding(query_vector)  # exactly 1024-d and finite, else EmbeddingDimensionError
        raw = np.asarray(query, dtype=np.float32)
        if float(np.linalg.norm(raw)) == 0.0:
            raise EmbeddingDimensionError("The query embedding is all zeros; cosine similarity is undefined.")
        unit = normalise(raw).tolist()

        distance = m.ChunkEmbedding.embedding.cosine_distance(unit).label("distance")
        stmt = (
            select(m.Chunk, distance)
            .join(m.ChunkEmbedding, m.ChunkEmbedding.chunk_pk == m.Chunk.id)
            .order_by(distance, m.Chunk.id)
            .limit(top_k)
        )
        exact = bool(self.source) or top_k > HNSW_MAX_EF_SEARCH
        if self.source:
            stmt = stmt.where(source_condition(self.source))

        with self._store._db("searching") as s:
            self._store._check_single_model(s)
            if exact:
                s.execute(text("SET LOCAL enable_indexscan = off"))
            elif top_k > HNSW_DEFAULT_EF_SEARCH:
                s.execute(text("SELECT set_config('hnsw.ef_search', :v, true)"), {"v": str(top_k)})
            rows = s.execute(stmt).all()
            hits = [
                Hit(score=float(1.0 - dist), record=search_record(chunk))
                for chunk, dist in rows
            ]
        return [h for h in hits if h.score >= min_score]
