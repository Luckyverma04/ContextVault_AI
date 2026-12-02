"""Legacy v1 index compatibility and the new merge helpers."""
import dataclasses

import joblib
import numpy as np
import pytest

from app.ingestion.models import Chunk, Locator
from app.services.answering import answer_question
from app.services.index_store import (
    INDEX_VERSION, Index, append_records, empty_index, ingested_part, load_index, normalise, save_index,
)
from tests.conftest import fake_embed, fake_embed_query

V1_TEXTS = ["the quarterly invoice total increased", "the printer ran out of toner"]


def v1_records():
    return [
        {"chunk_id": 0, "title": "video_02", "number": "02", "start": 0.0, "end": 5.1, "text": V1_TEXTS[0]},
        {"chunk_id": 1, "title": "video_13", "number": "13", "start": 10.0, "end": 15.0, "text": V1_TEXTS[1]},
    ]


def write_v1_file(path):
    # Exactly what Phase 1 wrote: no "version" key.
    joblib.dump({"records": v1_records(), "embeddings": normalise(fake_embed(V1_TEXTS))}, path)


def doc_chunk(text, page=2, ordinal=0, name="handbook.pdf", fid="f-doc"):
    return Chunk(fid, fid, "pdf", name, text, Locator(page_start=page, page_end=page), ordinal)


def test_v1_file_loads_unchanged(tmp_path):
    path = tmp_path / "old.joblib"
    write_v1_file(path)
    index = load_index(path)
    assert index.records == v1_records() and len(index) == 2
    assert all("file_id" not in r for r in index.records)  # not rewritten on load


def test_v1_index_answers_with_timestamps_exactly_as_before(tmp_path, settings):
    path = tmp_path / "old.joblib"
    write_v1_file(path)
    result = answer_question(
        "quarterly invoice total", load_index(path), dataclasses.replace(settings, min_score=0.2),
        embed_query_fn=fake_embed_query, generate_fn=lambda p, s: "It rose [1].",
    )
    src = result.sources[0]
    assert (src.title, src.source_type, src.location_label) == ("video_02", "video", "00:00 - 00:05")


def test_saved_index_carries_version_and_v1_readers_still_work(tmp_path):
    path = tmp_path / "i.joblib"
    save_index(Index(records=v1_records(), embeddings=normalise(fake_embed(V1_TEXTS))), path)
    raw = joblib.load(path)
    assert raw["version"] == INDEX_VERSION == 2
    assert set(raw) == {"version", "records", "embeddings"}  # a v1 reader only needs two of these


def test_newer_index_version_is_refused(tmp_path):
    path = tmp_path / "future.joblib"
    joblib.dump({"version": 99, "records": [], "embeddings": np.zeros((0, 0))}, path)
    with pytest.raises(ValueError, match="newer"):
        load_index(path)


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path):
    path = tmp_path / "i.joblib"
    save_index(Index(records=v1_records(), embeddings=normalise(fake_embed(V1_TEXTS))), path)
    save_index(Index(records=v1_records(), embeddings=normalise(fake_embed(V1_TEXTS))), path)
    assert [p.name for p in tmp_path.iterdir()] == ["i.joblib"]


def test_append_to_legacy_index_keeps_old_rows_and_renumbers_new_ones():
    base = Index(records=v1_records(), embeddings=normalise(fake_embed(V1_TEXTS)))
    texts = ["employees get twenty vacation days"]
    merged = append_records(base, [doc_chunk(texts[0]).to_record(0)], fake_embed(texts))
    assert merged.records[:2] == v1_records()
    assert merged.records[2]["chunk_id"] == 2 and merged.records[2]["file_id"] == "f-doc"
    assert merged.embeddings.shape == (3, 256)
    assert np.allclose(np.linalg.norm(merged.embeddings, axis=1), 1.0, atol=1e-5)
    assert len(base) == 2  # input untouched


def test_append_into_empty_index():
    out = append_records(empty_index(), [doc_chunk("hello world").to_record(0)], fake_embed(["hello world"]))
    assert len(out) == 1 and out.records[0]["chunk_id"] == 0


def test_append_nothing_returns_same_index():
    base = Index(records=v1_records(), embeddings=normalise(fake_embed(V1_TEXTS)))
    assert append_records(base, [], np.zeros((0, 256), dtype=np.float32)) is base


def test_append_rejects_dimension_mismatch():
    base = Index(records=v1_records(), embeddings=normalise(fake_embed(V1_TEXTS)))
    with pytest.raises(ValueError, match="Embedding size mismatch"):
        append_records(base, [doc_chunk("x").to_record(0)], np.ones((1, 8), dtype=np.float32))


def test_append_rejects_count_mismatch():
    with pytest.raises(ValueError):
        append_records(empty_index(), [doc_chunk("x").to_record(0)], np.ones((2, 4), dtype=np.float32))


def test_document_sources_show_page_not_timestamps(settings):
    texts = ["employees get twenty vacation days", *V1_TEXTS]
    records = [doc_chunk(texts[0], page=7).to_record(0)] + [dict(r, chunk_id=i + 1) for i, r in enumerate(v1_records())]
    index = Index(records=records, embeddings=normalise(fake_embed(texts)))
    result = answer_question(
        "vacation days employees", index, dataclasses.replace(settings, min_score=0.2),
        embed_query_fn=fake_embed_query, generate_fn=lambda p, s: "Twenty days [1].",
    )
    src = result.sources[0]
    assert (src.title, src.source_type, src.location_label, src.file_id) == ("handbook.pdf", "pdf", "p. 7", "f-doc")


def test_mixed_index_keeps_video_and_document_sources_distinct(settings):
    texts = ["invoice totals in the handbook table", *V1_TEXTS]
    records = [doc_chunk(texts[0]).to_record(0)] + [dict(r, chunk_id=i + 1) for i, r in enumerate(v1_records())]
    index = Index(records=records, embeddings=normalise(fake_embed(texts)))
    result = answer_question(
        "quarterly invoice total", index, dataclasses.replace(settings, min_score=0.1),
        embed_query_fn=fake_embed_query, generate_fn=lambda p, s: "See [1] and [2].",
    )
    kinds = {s.source_type: s.location_label for s in result.retrieved}
    assert kinds.get("video") == "00:00 - 00:05"


def test_ingested_part_selects_only_documents():
    texts = ["doc text here", *V1_TEXTS]
    records = [doc_chunk(texts[0]).to_record(0)] + [dict(r, chunk_id=i + 1) for i, r in enumerate(v1_records())]
    index = Index(records=records, embeddings=normalise(fake_embed(texts)))
    kept = ingested_part(index)
    assert [r["title"] for r in kept.records] == ["handbook.pdf"] and kept.embeddings.shape == (1, 256)
    assert len(ingested_part(Index(records=v1_records(), embeddings=normalise(fake_embed(V1_TEXTS))))) == 0
