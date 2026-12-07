"""Step 4: find the chunks most similar to a question."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from app.services.index_store import Index, normalise

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "why", "can", "could",
    "would", "should", "about", "into", "your", "have", "has", "had", "does",
    "did", "not", "but", "all", "any", "she", "his", "her", "its", "they",
})


@dataclass
class Hit:
    score: float
    record: dict


def _query_terms(query_text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(query_text.lower()) if t not in _STOPWORDS}


def search(
    index: Index,
    query_vector: np.ndarray,
    top_k: int,
    min_score: float,
    query_text: str | None = None,
) -> list[Hit]:
    """Top `top_k` chunks by cosine similarity (optionally boosted by exact keyword overlap),
    dropping anything below `min_score`.
    """
    if top_k <= 0:
        return []
    # A storage backend that ranks inside its own database (PostgreSQL + pgvector) provides its
    # own `search(query_vector, top_k, min_score)` returning the same `Hit` list.
    if query_text:
        hybrid_search = getattr(index, "search_hybrid", None)
        if callable(hybrid_search):
            return hybrid_search(query_text, query_vector, top_k, min_score)
    backend_search = getattr(index, "search", None)
    if callable(backend_search):
        return backend_search(query_vector, top_k, min_score)
    if len(index) == 0:
        return []
    scores = index.embeddings @ normalise(query_vector)
    if query_text:
        terms = _query_terms(query_text)
        if terms:
            boosts = np.zeros(len(scores), dtype=np.float32)
            for idx, rec in enumerate(index.records):
                if scores[idx] < max(0.15, min_score * 0.65):
                    continue
                haystack = f"{rec.get('title', '')} {rec.get('text', '')}".lower()
                matched = sum(1 for t in terms if t in haystack)
                if matched:
                    boosts[idx] = 0.12 * (matched / len(terms))
            scores = np.clip(scores + boosts, -1.0, 1.0)
    order = np.argsort(-scores)[:top_k]
    return [
        Hit(score=float(scores[i]), record=index.records[int(i)])
        for i in order
        if scores[i] >= min_score
    ]
