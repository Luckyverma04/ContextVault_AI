import numpy as np

from app.services.index_store import Index, normalise
from app.services.retrieval import search


def make_index():
    vectors = normalise(np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32))
    records = [{"chunk_id": i, "title": f"v{i}", "number": str(i), "start": 0, "end": 1, "text": f"t{i}"} for i in range(4)]
    return Index(records=records, embeddings=vectors)


def test_orders_by_similarity():
    hits = search(make_index(), np.array([1, 0, 0], dtype=np.float32), top_k=3, min_score=0.0)
    assert [h.record["chunk_id"] for h in hits[:2]] == [0, 1]
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_respects_top_k():
    assert len(search(make_index(), np.array([1, 1, 1], dtype=np.float32), top_k=2, min_score=0.0)) == 2


def test_threshold_drops_irrelevant_chunks():
    hits = search(make_index(), np.array([1, 0, 0], dtype=np.float32), top_k=4, min_score=0.5)
    assert [h.record["chunk_id"] for h in hits] == [0, 1]


def test_nothing_above_threshold_returns_empty():
    assert search(make_index(), np.array([-1, 0, 0], dtype=np.float32), top_k=4, min_score=0.5) == []


def test_positional_lookup_is_correct_for_non_default_record_order():
    # Regression test for the old df.loc[...] bug: results must map to the right record.
    index = make_index()
    index.records = list(reversed(index.records))
    index.embeddings = index.embeddings[::-1].copy()
    hits = search(index, np.array([0, 1, 0], dtype=np.float32), top_k=1, min_score=0.0)
    assert hits[0].record["chunk_id"] == 2


def test_empty_index_and_zero_top_k():
    empty = Index(records=[], embeddings=np.zeros((0, 3), dtype=np.float32))
    assert search(empty, np.array([1, 0, 0], dtype=np.float32), 5, 0.0) == []
    assert search(make_index(), np.array([1, 0, 0], dtype=np.float32), 0, 0.0) == []
