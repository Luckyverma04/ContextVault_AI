"""User-scoped semantic answer caching with automatic knowledge-base invalidation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Any, Optional
import uuid

import numpy as np
from sqlalchemy import delete, or_, select, text
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db import models as m
from app.db.vectors import validate_embedding
from app.services.answering import AnswerResult, Source


def knowledge_fingerprint(session: Session, owner_id: uuid.UUID, settings: Settings) -> str:
    """Cheap fingerprint of one owner's searchable data, from PostgreSQL row versions.

    Every INSERT, UPDATE or DELETE of a document, chunk or embedding changes the row version
    (`xmin`) or the set of rows, so any change yields a different fingerprint. Only keys and row
    versions are hashed (never the 1024-float vectors or the text), so this stays fast on big vaults.
    """
    digests = session.execute(text("""
        SELECT
            (SELECT encode(sha256(convert_to(coalesce(string_agg(d.file_id || ':' || d.xmin::text, ',' ORDER BY d.file_id), ''), 'UTF8')), 'hex')
             FROM documents d WHERE d.owner_id = :owner_id),
            (SELECT encode(sha256(convert_to(coalesce(string_agg(c.id::text || ':' || c.xmin::text, ',' ORDER BY c.id), ''), 'UTF8')), 'hex')
             FROM chunks c WHERE c.owner_id = :owner_id),
            (SELECT encode(sha256(convert_to(coalesce(string_agg(e.chunk_pk::text || ':' || e.xmin::text, ',' ORDER BY e.chunk_pk), ''), 'UTF8')), 'hex')
             FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_pk
             WHERE c.owner_id = :owner_id)
    """), {"owner_id": owner_id}).one()
    # The Ollama URL is deliberately not part of this: the same models behind a different host
    # (localhost vs a Docker service name) give the same answers.
    active_llm = (
        f"gemini:{settings.gemini_model}"
        if (settings.llm_provider != "ollama" and bool(settings.gemini_api_key))
        else f"ollama:{settings.llm_model}"
    )
    payload = json.dumps([
        "answer-v3", settings.embed_model, active_llm,
        settings.top_k, settings.min_score, *digests,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_dict(source: Source) -> dict[str, Any]:
    return {
        "ref": source.ref, "title": source.title, "number": source.number, "start": source.start,
        "end": source.end, "score": source.score, "source_type": source.source_type,
        "locator_label": source.locator_label, "file_id": source.file_id,
    }


def _source(value: dict[str, Any]) -> Source:
    return Source(
        ref=int(value["ref"]), title=str(value["title"]), number=str(value.get("number", "")),
        start=float(value.get("start", 0)), end=float(value.get("end", 0)), score=float(value.get("score", 0)),
        source_type=str(value.get("source_type", "video")), locator_label=str(value.get("locator_label", "")),
        file_id=str(value.get("file_id", "")),
    )


def get_cached_answer(
    session: Session,
    *,
    owner_id: uuid.UUID,
    query_vector: np.ndarray,
    fingerprint: str,
    settings: Settings,
) -> Optional[AnswerResult]:
    if not settings.semantic_cache_enabled:
        return None
    vector = validate_embedding(query_vector)
    if not any(vector):
        return None
    # Exact scan: an approximate HNSW scan would filter by owner/fingerprint only after fetching its
    # nearest rows across ALL users, which can hide a valid entry (a false cache miss). This table is
    # filtered down to one owner's current entries by the btree index, so exact is cheap.
    session.execute(text("SET LOCAL enable_indexscan = off"))
    distance = m.SemanticCacheEntry.question_embedding.cosine_distance(vector).label("distance")
    stmt = (
        select(m.SemanticCacheEntry, distance)
        .where(
            m.SemanticCacheEntry.knowledge_fingerprint == fingerprint,
            m.SemanticCacheEntry.expires_at > datetime.now(timezone.utc),
            m.SemanticCacheEntry.owner_id == owner_id,
        )
        .order_by(distance, m.SemanticCacheEntry.id)
        .limit(1)
    )
    row = session.execute(stmt).first()
    if row is None or float(1.0 - row[1]) < settings.semantic_cache_threshold:
        return None
    entry = row[0]
    return AnswerResult(
        answer=entry.answer,
        grounded=entry.grounded,
        sources=[_source(item) for item in (entry.sources or [])],
        retrieved=[_source(item) for item in (entry.retrieved_sources or [])],
    )


def put_cached_answer(
    session: Session,
    *,
    owner_id: uuid.UUID,
    question: str,
    query_vector: np.ndarray,
    fingerprint: str,
    result: AnswerResult,
    settings: Settings,
) -> None:
    if not settings.semantic_cache_enabled:
        return
    vector = validate_embedding(query_vector)
    if not any(vector):
        return
    now = datetime.now(timezone.utc)
    # Drop this owner's expired entries and any entry made for an older knowledge base: they can
    # never be hit again, and leaving them for the TTL only bloats the table and its vector index.
    session.execute(delete(m.SemanticCacheEntry).where(
        m.SemanticCacheEntry.owner_id == owner_id,
        or_(
            m.SemanticCacheEntry.expires_at <= now,
            m.SemanticCacheEntry.knowledge_fingerprint != fingerprint,
        ),
    ))
    session.add(
        m.SemanticCacheEntry(
            owner_id=owner_id,
            question=question,
            question_embedding=vector,
            answer=result.answer,
            grounded=result.grounded,
            sources=[_source_dict(item) for item in result.sources],
            retrieved_sources=[_source_dict(item) for item in result.retrieved],
            knowledge_fingerprint=fingerprint,
            expires_at=now + timedelta(seconds=settings.semantic_cache_ttl_seconds),
        )
    )
