"""Integration tests against a real PostgreSQL + pgvector database.

Skipped unless TEST_DATABASE_URL is set. They run inside a throw-away schema that is dropped
afterwards, so they are safe on a dev database (still: never point this at production).

    $env:TEST_DATABASE_URL = "postgresql://user:pass@localhost:5432/contextvault_test"
    python -m pytest tests/test_db_postgres_integration.py -v
"""
import os
import uuid

import pytest

TEST_URL = os.getenv("TEST_DATABASE_URL", "").strip()
pytestmark = pytest.mark.skipif(not TEST_URL, reason="TEST_DATABASE_URL is not set (no PostgreSQL/pgvector available)")

if TEST_URL:
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy import create_engine, func, select, text
    from sqlalchemy.exc import DataError, IntegrityError, ProgrammingError
    from sqlalchemy.orm import Session

    from app.db.base import Base
    from app.db.health import check_database
    from app.db.init_db import alembic_config, init_database, run_migrations
    from app.db.models import Chunk, ChunkEmbedding, Document
    from app.db.session import normalize_database_url, session_scope, create_session_factory


def vec(i: int, dim: int = 1024) -> list[float]:
    v = [0.0] * dim
    v[i % dim] = 1.0
    return v


@pytest.fixture(scope="module")
def engine():
    schema = "cv_test_" + uuid.uuid4().hex[:10]
    admin = create_engine(normalize_database_url(TEST_URL))
    with admin.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    eng = create_engine(normalize_database_url(TEST_URL), connect_args={"options": f"-csearch_path={schema},public"})
    try:
        init_database(eng)
        # Safety net: everything below must run in the throw-away schema, never in another schema
        # that happens to be on the search_path (e.g. an already-migrated "public").
        with eng.connect() as conn:
            found = {r[0] for r in conn.execute(text(
                "SELECT tablename FROM pg_tables WHERE schemaname = :s"), {"s": schema})}
            current = conn.execute(text("SELECT current_schema()")).scalar_one()
        assert current == schema and {"documents", "chunks", "chunk_embeddings", "alembic_version"} <= found, found
        yield eng
    finally:
        eng.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


@pytest.fixture
def session(engine):
    with Session(engine) as s:
        yield s
        s.rollback()
        s.execute(text("TRUNCATE documents CASCADE"))
        s.commit()


def make_doc(file_id="a" * 32, **kw):
    return Document(file_id=file_id, root_file_id=kw.pop("root_file_id", file_id), name="f.pdf", source_path="/f.pdf",
                    source_type="pdf", size_bytes=1, sha256="0" * 64, status="indexed", **kw)


def add_chunk(session, doc, ordinal, text_, vector=None, **kw):
    chunk = Chunk(file_id=doc.file_id, root_file_id=doc.root_file_id, chunk_key=f"{doc.file_id}:{ordinal}",
                  title=doc.name, number=doc.name, text=text_, source_type="pdf", locator=kw.pop("locator", {}), **kw)
    chunk.embedding = ChunkEmbedding(embedding=vector or vec(ordinal), model="bge-m3")
    session.add(chunk)
    return chunk


def test_health_check_reports_ok(engine):
    report = check_database(engine)
    assert report.ok, report.to_dict()
    assert report.pgvector_installed and report.schema_up_to_date and not report.missing_tables


def test_init_is_idempotent(engine):
    assert init_database(engine).ok and init_database(engine).ok


def test_models_match_migration_no_drift(engine):
    with engine.connect() as conn:
        ctx = MigrationContext.configure(
            conn, opts={"compare_type": True, "include_object": lambda o, n, t, r, c: not (t == "table" and n == "alembic_version")})
        diff = compare_metadata(ctx, Base.metadata)
    assert diff == []


def test_expected_indexes_present(engine, session):
    rows = session.execute(text(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema()")).all()
    defs = {n: d for n, d in rows}
    assert "USING hnsw" in defs["ix_chunk_embeddings_embedding_hnsw"] and "vector_cosine_ops" in defs["ix_chunk_embeddings_embedding_hnsw"]
    assert "USING gin" in defs["ix_chunks_text_search"]
    assert "USING gin" in defs["ix_chunks_locator"] and "USING gin" in defs["ix_chunks_metadata"]
    assert "uq_chunks_chunk_key" in defs


def test_insert_and_record_round_trip_with_jsonb(session):
    doc = make_doc()
    chunk = add_chunk(session, doc, 0, "alpha beta", locator={"page_start": 2, "section": "Intro"})
    session.add(doc)
    session.commit()
    session.expire_all()
    row = session.execute(select(Chunk)).scalar_one()
    record = row.to_record()
    assert record["locator"] == {"page_start": 2, "section": "Intro"}
    assert record["chunk_key"] == f"{'a' * 32}:0" and record["source_type"] == "pdf"
    assert session.execute(select(func.count()).select_from(Document).where(
        Chunk.locator["page_start"].astext == "2").join(Chunk)).scalar_one() == 1


def test_documents_round_trip_manifest_dict(session):
    session.add(make_doc(warnings=["w1"]))
    session.commit()
    session.expire_all()
    data = session.get(Document, "a" * 32).to_dict()
    assert data["warnings"] == ["w1"] and data["status"] == "indexed"


def test_vector_cosine_nearest_neighbour(session):
    doc = make_doc()
    for i in range(4):
        add_chunk(session, doc, i, f"chunk number {i}")
    session.add(doc)
    session.commit()
    query = vec(2)
    distance = ChunkEmbedding.embedding.cosine_distance(query)
    top = session.execute(select(Chunk.text, distance).join(ChunkEmbedding, ChunkEmbedding.chunk_pk == Chunk.id)
                          .order_by(distance).limit(1)).one()
    assert top.text == "chunk number 2" and top[1] == pytest.approx(0.0, abs=1e-6)


def test_full_text_search(session):
    doc = make_doc()
    add_chunk(session, doc, 0, "the quarterly revenue grew")
    add_chunk(session, doc, 1, "completely unrelated sentence")
    session.add(doc)
    session.commit()
    hits = session.execute(select(Chunk.text).where(
        Chunk.text_search.op("@@")(func.plainto_tsquery("simple", "revenue")))).scalars().all()
    assert hits == ["the quarterly revenue grew"]


def test_database_rejects_wrong_vector_dimension_even_without_the_python_check(session):
    doc = make_doc()
    chunk = add_chunk(session, doc, 0, "x")
    session.add(doc)
    session.commit()
    with pytest.raises((DataError, ProgrammingError, Exception)) as exc:
        session.execute(text("INSERT INTO chunk_embeddings (chunk_pk, embedding) VALUES (:id, :v)"),
                        {"id": chunk.id + 1000, "v": "[" + ",".join(["0"] * 256) + "]"})
    assert "dimension" in str(exc.value).lower() or "foreign key" in str(exc.value).lower()
    session.rollback()
    with pytest.raises(Exception) as exc2:
        session.execute(text("INSERT INTO chunk_embeddings (chunk_pk, embedding) VALUES (:id, :v)"),
                        {"id": chunk.id, "v": "[" + ",".join(["0"] * 256) + "]"})
    assert "expected 1024 dimensions" in str(exc2.value)


def test_chunk_key_must_be_unique_but_null_keys_may_repeat(session):
    doc = make_doc()
    session.add(doc)
    session.add_all([Chunk(title="v", number="1", text="a"), Chunk(title="v", number="1", text="b")])
    session.commit()  # two legacy-style rows with NULL chunk_key are fine
    add_chunk(session, doc, 0, "one")
    session.commit()
    session.add(Chunk(file_id=doc.file_id, chunk_key=f"{doc.file_id}:0", title="t", number="n", text="dup"))
    with pytest.raises(IntegrityError):
        session.commit()


def test_deleting_document_cascades_to_chunks_and_embeddings(session):
    doc = make_doc()
    add_chunk(session, doc, 0, "one")
    session.add(doc)
    session.commit()
    session.delete(session.get(Document, doc.file_id))
    session.commit()
    for table in ("chunks", "chunk_embeddings"):
        assert session.execute(text(f"SELECT count(*) FROM {table}")).scalar_one() == 0


def test_status_check_constraint(session):
    session.add(make_doc())
    session.commit()
    session.execute(text("UPDATE documents SET status = 'indexed'"))
    with pytest.raises(IntegrityError):
        session.execute(text("UPDATE documents SET status = 'bogus'"))
    session.rollback()


def test_session_scope_commits_and_rolls_back(engine):
    factory = create_session_factory(engine)
    with session_scope(factory) as s:
        s.add(make_doc("b" * 32))
    with pytest.raises(RuntimeError):
        with session_scope(factory) as s:
            s.add(make_doc("c" * 32))
            s.flush()
            raise RuntimeError("boom")
    with Session(engine) as s:
        ids = {d.file_id for d in s.execute(select(Document)).scalars()}
        s.execute(text("TRUNCATE documents CASCADE"))
        s.commit()
    assert ids == {"b" * 32}


def test_downgrade_then_upgrade(engine):
    command.downgrade(alembic_config(engine), "base")
    assert not check_database(engine).ok and check_database(engine).missing_tables
    run_migrations(engine)
    assert check_database(engine).ok
