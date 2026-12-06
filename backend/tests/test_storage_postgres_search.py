"""Stage 3: PostgresStore.open_search / pgvector retrieval / `ask` on PostgreSQL.

WRITTEN BUT NOT EXECUTED where this was authored (no PostgreSQL available). Run locally against a
DEDICATED test database (throw-away schema, dropped afterwards):

    $env:TEST_DATABASE_URL = "postgresql://USER:PASSWORD@HOST/contextvault_test?sslmode=require"
    $env:REQUIRE_PG_TESTS = "1"
    python -m pytest tests/test_storage_postgres_search.py -v -rs
"""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("alembic")

from sqlalchemy import text  # noqa: E402

from app import cli  # noqa: E402
from app.db.vectors import EmbeddingDimensionError  # noqa: E402
from app.ingestion.models import Chunk, FileNode, FileStatus, Locator  # noqa: E402
from app.services import index_store  # noqa: E402
from app.services.answering import answer_question  # noqa: E402
from app.services.index_store import Index  # noqa: E402
from app.services.retrieval import search  # noqa: E402
from app.storage.base import StorageError  # noqa: E402
from app.storage.postgres_store import PostgresStore  # noqa: E402
from tests.pg_support import embed_1024, requires_pg, schema_engine  # noqa: E402

pytestmark = requires_pg


def q(text_):
    return embed_1024([text_])[0]


def query_embed(text_, settings=None):
    return q(text_)


@pytest.fixture(scope="module")
def engine():
    with schema_engine() as eng:
        yield eng


@pytest.fixture
def pg_settings(settings):
    return dataclasses.replace(settings, storage_backend="postgres", database_url="postgresql://unused:unused@localhost/x",
                               min_score=0.2)


@pytest.fixture
def store(engine, pg_settings):
    s = PostgresStore(pg_settings, engine=engine)
    yield s
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE documents CASCADE"))


def add(store, fid, name, texts, source_type="txt", sha=None):
    node = FileNode(fid, fid, name, f"/x/{name}", source_type, 3, sha or (fid[0] * 64), FileStatus.INDEXED,
                    chunk_count=len(texts))
    chunks = [Chunk(fid, fid, source_type, name, t, Locator(line_start=i + 1, line_end=i + 2), i)
              for i, t in enumerate(texts)]
    store.add_file(node, chunks, embed_1024(texts))
    return chunks


TEXTS = ["quarterly revenue grew twenty percent", "the printer ran out of toner", "holiday schedule for december"]


def test_empty_database_gives_an_actionable_error(store):
    with pytest.raises(StorageError) as exc:
        store.open_search()
    assert "no indexed chunks" in str(exc.value) and "ingest" in str(exc.value)


def test_unmigrated_schema_explains_how_to_fix_it(pg_settings):
    with schema_engine(migrate=False) as empty:
        with pytest.raises(StorageError) as exc:
            PostgresStore(pg_settings, engine=empty).open_search()
    assert "python -m app.db init" in str(exc.value)


def test_ranks_by_similarity_and_returns_the_expected_record_shape(store, pg_settings):
    add(store, "a" * 32, "finance.txt", TEXTS)
    index = store.open_search()
    assert len(index) == 3
    hits = search(index, q("quarterly revenue grew"), top_k=3, min_score=-1.0)
    assert [h.record["text"] for h in hits][0] == TEXTS[0]
    assert all(hits[i].score >= hits[i + 1].score for i in range(len(hits) - 1))
    rec = hits[0].record
    assert {"chunk_id", "title", "number", "start", "end", "text"} <= set(rec)
    assert rec["file_id"] == "a" * 32 and rec["source_type"] == "txt" and rec["locator"] == {"line_start": 1, "line_end": 2}
    assert rec["chunk_key"] == "a" * 32 + ":0"


def test_scores_match_the_file_backend(store):
    add(store, "a" * 32, "finance.txt", TEXTS)
    vectors = index_store.normalise(embed_1024(TEXTS))
    file_index = Index(records=[{"chunk_id": i, "title": "finance.txt", "number": "", "start": 0, "end": 0, "text": t}
                                for i, t in enumerate(TEXTS)], embeddings=vectors)
    query = q("printer toner")
    expected = search(file_index, query, top_k=3, min_score=-1.0)
    got = search(store.open_search(), query, top_k=3, min_score=-1.0)
    assert [h.record["text"] for h in got] == [h.record["text"] for h in expected]
    for a, b in zip(got, expected):
        assert abs(a.score - b.score) < 1e-4


def test_top_k_and_min_score(store):
    add(store, "a" * 32, "finance.txt", TEXTS)
    index = store.open_search()
    assert len(search(index, q("anything at all"), top_k=2, min_score=-1.0)) == 2
    assert search(index, q("zzzz qqqq"), top_k=3, min_score=0.9) == []
    assert search(index, q("printer toner"), top_k=0, min_score=-1.0) == []
    hits = search(index, q("printer toner"), top_k=3, min_score=0.5)
    assert [h.record["text"] for h in hits] == [TEXTS[1]]


def test_answer_question_end_to_end_with_citations(store, pg_settings):
    add(store, "a" * 32, "finance.txt", TEXTS)
    result = answer_question("revenue grew twenty", store.open_search(), pg_settings, query_embed,
                             lambda prompt, s: "Revenue rose [1].")
    assert result.grounded and result.sources[0].title == "finance.txt"
    assert result.sources[0].location_label == "lines 1-2" and result.sources[0].file_id == "a" * 32


def test_nothing_relevant_says_not_found_without_the_llm(store, pg_settings):
    add(store, "a" * 32, "finance.txt", TEXTS)

    def boom(p, s):
        raise AssertionError("LLM must not be called")

    result = answer_question("zzzz qqqq", store.open_search(), dataclasses.replace(pg_settings, min_score=0.95),
                             query_embed, boom)
    assert not result.grounded


# ---- source filter ---------------------------------------------------------------------------------
def test_source_matches_name_case_insensitively_and_file_id_prefix(store):
    add(store, "a1" + "0" * 30, "Finance Report.txt", TEXTS[:1])
    add(store, "b2" + "0" * 30, "holidays.txt", TEXTS[2:])
    by_name = search(store.open_search("FINANCE"), q("holiday"), 5, -1.0)
    assert {h.record["title"] for h in by_name} == {"Finance Report.txt"}
    by_id = search(store.open_search("b2"), q("quarterly"), 5, -1.0)
    assert {h.record["title"] for h in by_id} == {"holidays.txt"}


def test_source_wildcards_are_literal(store):
    add(store, "a" * 32, "a_b.txt", ["alpha one"])
    add(store, "b" * 32, "axb.txt", ["alpha two"])
    add(store, "c" * 32, "100%_done.txt", ["alpha three"])
    titles = lambda src: {h.record["title"] for h in search(store.open_search(src), q("alpha"), 10, -1.0)}  # noqa: E731
    assert titles("a_b") == {"a_b.txt"}          # '_' is not "any character"
    assert titles("100%") == {"100%_done.txt"}
    assert titles("%") == {"100%_done.txt"}      # '%' is not "match everything"
    assert titles("_") == {"a_b.txt", "100%_done.txt"}
    with pytest.raises(ValueError):
        store.open_search("a\\")


def test_source_without_a_match_lists_what_is_available(store):
    add(store, "a" * 32, "finance.txt", TEXTS[:1])
    with pytest.raises(ValueError) as exc:
        store.open_search("nonexistent")
    assert "No indexed file matches 'nonexistent'" in str(exc.value) and "finance.txt" in str(exc.value)
    with pytest.raises(ValueError):
        store.open_search("   ")


def test_filtered_search_still_returns_top_k_when_other_files_rank_higher(store):
    """An approximate index scan + WHERE can under-return; the filtered query is exact."""
    add(store, "a" * 32, "big.txt", [f"alpha beta gamma {i}" for i in range(80)])
    add(store, "b" * 32, "small.txt", ["delta epsilon one", "delta epsilon two", "delta epsilon three"])
    hits = search(store.open_search("small"), q("alpha beta gamma"), top_k=3, min_score=-1.0)
    assert len(hits) == 3 and {h.record["title"] for h in hits} == {"small.txt"}


def test_large_top_k_beyond_the_hnsw_default_is_served(store):
    add(store, "a" * 32, "big.txt", [f"alpha beta {i}" for i in range(60)])
    assert len(search(store.open_search(), q("alpha beta"), top_k=55, min_score=-1.0)) == 55


# ---- validation ------------------------------------------------------------------------------------
def test_query_vector_validation(store):
    add(store, "a" * 32, "finance.txt", TEXTS)
    index = store.open_search()
    with pytest.raises(EmbeddingDimensionError):
        search(index, np.ones(256, dtype=np.float32), 3, 0.0)
    with pytest.raises(EmbeddingDimensionError):
        search(index, np.zeros(1024, dtype=np.float32), 3, 0.0)
    nan = np.ones(1024, dtype=np.float32)
    nan[3] = np.nan
    with pytest.raises(EmbeddingDimensionError):
        search(index, nan, 3, 0.0)


def test_a_different_embedding_model_is_refused_for_search(store, engine, pg_settings):
    add(store, "a" * 32, "finance.txt", TEXTS)
    other = PostgresStore(dataclasses.replace(pg_settings, embed_model="other-model"), engine=engine)
    with pytest.raises(StorageError) as exc:
        other.open_search()
    assert "bge-m3" in str(exc.value) and "other-model" in str(exc.value)


def test_legacy_video_chunks_keep_the_original_record_shape_and_timestamps(store, pg_settings):
    records = [{"chunk_id": 0, "title": "video_05", "number": "05", "start": 0.0, "end": 5.0,
                "text": "customers reported slow loading on the checkout page"}]
    store.replace_video_chunks(lambda: Index(records=records, embeddings=index_store.normalise(embed_1024([records[0]["text"]]))))
    index = store.open_search()
    hit = search(index, q("slow checkout loading"), 3, -1.0)[0]
    assert hit.record == records[0]  # exactly the six legacy keys
    result = answer_question("slow checkout", index, pg_settings, query_embed, lambda p, s: "It is slow [1].")
    assert result.sources[0].location_label == "00:00 - 00:05" and result.sources[0].source_type == "video"


def test_database_failure_during_search_is_a_clean_error(store, engine, pg_settings):
    add(store, "a" * 32, "finance.txt", TEXTS)
    index = store.open_search()
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE chunk_embeddings RENAME TO chunk_embeddings_gone"))
    try:
        with pytest.raises(StorageError) as exc:
            search(index, q("printer"), 3, 0.0)
        assert "unused" not in str(exc.value)
    finally:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE chunk_embeddings_gone RENAME TO chunk_embeddings"))


# ---- CLI ---------------------------------------------------------------------------------------------
def test_ask_cli_runs_on_postgres(monkeypatch, store, pg_settings, capsys):
    add(store, "a" * 32, "finance.txt", TEXTS)
    monkeypatch.setattr(cli, "get_settings", lambda: pg_settings)
    monkeypatch.setattr(cli, "get_store", lambda s: store)
    real = answer_question
    monkeypatch.setattr(cli, "answer_question",
                        lambda qn, idx, st: real(qn, idx, st, query_embed, lambda p, s: "Revenue grew [1]."))
    assert cli.main(["ask", "--source", "finance", "revenue", "grew", "twenty"]) == 0
    out = capsys.readouterr().out
    assert "Revenue grew [1]." in out and "finance.txt" in out and "lines 1-2" in out
    assert cli.main(["ask", "--source", "nothing-matches", "revenue"]) == 1
    assert "No indexed file matches" in capsys.readouterr().err


def test_owner_scoped_search_error_does_not_list_other_users_files(engine, pg_settings):
    from sqlalchemy.orm import Session
    from app.db import models as m

    with Session(engine) as s:
        owner, other = m.User(email="own@example.com", password_hash="h"), m.User(email="oth@example.com", password_hash="h")
        s.add_all([owner, other])
        s.commit()
        owner_id, other_id = owner.id, other.id
    try:
        mine = PostgresStore(pg_settings, engine=engine, owner_id=owner_id)
        theirs = PostgresStore(pg_settings, engine=engine, owner_id=other_id)
        node_a = FileNode(file_id="a" * 32, root_file_id="a" * 32, name="mine.txt", source_path="/m.txt",
                          source_type="txt", size_bytes=3, sha256="1" * 64, status=FileStatus.INDEXED)
        node_b = FileNode(file_id="b" * 32, root_file_id="b" * 32, name="secret-salary.txt", source_path="/s.txt",
                          source_type="txt", size_bytes=3, sha256="2" * 64, status=FileStatus.INDEXED)
        for st, nd, title in ((mine, node_a, "mine.txt"), (theirs, node_b, "secret-salary.txt")):
            chunk = Chunk(file_id=nd.file_id, root_file_id=nd.file_id, source_type="txt", title=title,
                          text="alpha", locator=Locator(line_start=1, line_end=1), ordinal=0)
            st.add_file(nd, [chunk], embed_1024(["alpha"]))
        with pytest.raises(ValueError) as exc:
            mine.open_search("no-such-file", owner_id=owner_id)
        assert "mine.txt" in str(exc.value) and "secret-salary" not in str(exc.value)
    finally:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE users, documents CASCADE"))
