"""Step 4: find the chunks most similar to a question."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.index_store import Index, normalise


@dataclass
class Hit:
    score: float
    record: dict


def search(index: Index, query_vector: np.ndarray, top_k: int, min_score: float) -> list[Hit]:
    """Top `top_k` chunks by cosine similarity, dropping anything below `min_score`.

    Because stored vectors are unit length, cosine similarity is just a dot product.
    Rows are addressed by position, so there is no label/position mix-up.
    """
    if len(index) == 0 or top_k <= 0:
        return []
    scores = index.embeddings @ normalise(query_vector)
    order = np.argsort(-scores)[:top_k]
    return [
        Hit(score=float(scores[i]), record=index.records[int(i)])
        for i in order
        if scores[i] >= min_score
    ]
