"""PostgresStore write path (Stage 2) against a real PostgreSQL + pgvector database.

WRITTEN BUT NOT EXECUTED where this was authored (no PostgreSQL available). Run locally:

    $env:TEST_DATABASE_URL = "postgresql://USER:PASSWORD@HOST/contextvault_test?sslmode=require"
    python -m pytest tests/test_storage_postgres.py -v
"""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("alembic")

from sqlalchemy import func, select, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.db import models as m  # noqa: E402
from app.db.vectors import EmbeddingDimensionError  # noqa: E402
from app.ingestion.models import Chunk, ErrorCode, FileNode, FileStatus, Locator  # noqa: E402
from app.ingestion.pipeline import ingest_paths  # noqa: E402
from app.storage.base import StorageError  # noqa: E402
from app.storage.postgres_store import PostgresStore  # noqa: E402
from tests.pg_support import embed_1024, requires_pg, schema_engine  # noqa: E402

pytestmark = requires_pg


@pytest.fixture(scope="module")
def engine():
    with schema_engine() as eng:
        yield eng


@pytest.fixture
def pg_settings(settings):
    return dataclasses.replace(settings, storage_backend="postgres", database_url="postgresql://unused:unused@localhost/x")


@pytest.fixture
def store(engine, pg_settings):
    s = PostgresStore(pg_settings, engine=engine)
    yield s
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE documents CASCADE"))


def node(file_id="f" * 32, sha="a" * 64, status=FileStatus.INDEXED, path="/x/a.txt", **kw):
    return FileNode(file_id=file_id, root_file_id=file_id, name="a.txt", source_path=path, source_type="txt",
                    size_bytes=3, sha256=sha, status=status, **kw)


def chunks(file_id="f" * 32, n=2):
    return [Chunk(file_id=file_id, root_file_id=file_id, source_type="txt", title="a.txt", text=f"alpha beta {i}",
                  locator=Locator(line_start=i + 1, line_end=i + 2), ordinal=i) for i in range(n)]


def counts(engine):
    with Session(engine) as s:
        return tuple(s.execute(select(func.count()).select_from(t)).scalar_one()
                     for t in (m.Document, m.Chunk, m.ChunkEmbedding))


def test_begin_ingest_on_migrated_schema(store):
    store.begin_ingest()


def test_begin_ingest_on_unmigrated_schema_explains_how_to_fix_it(pg_settings):
    with schema_engine(migrate=False) as empty:
        with pytest.raises(StorageError) as exc:
            PostgresStore(pg_settings, engine=empty).begin_ingest()
    assert "python -m app.db init" in str(exc.value)


def test_add_file_writes_document_chunks_and_embeddings(store, engine):
    store.add_file(node(chunk_count=2), chunks(), embed_1024(["alpha beta 0", "alpha beta 1"]))
    assert counts(engine) == (1, 2, 2)
    with Session(engine) as s:
        doc = s.get(m.Document, "f" * 32)
        assert doc.status == "indexed" and doc.chunk_count == 2 and doc.sha256 == "a" * 64
        rows = s.execute(select(m.Chunk).order_by(m.Chunk.chunk_id)).scalars().all()
        assert [r.chunk_key for r in rows] == [f"{'f' * 32}:0", f"{'f' * 32}:1"]
        assert [r.chunk_id for r in rows] == [0, 1]
        assert rows[0].locator == {"line_start": 1, "line_end": 2} and rows[0].source_type == "txt"
        emb = np.asarray(rows[0].embedding.embedding, dtype=np.float32)
        assert emb.shape == (1024,) and abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4  # stored unit-length
        assert rows[0].embedding.model == "bge-m3"


def test_find_duplicate_only_matches_indexed_files(store):
    assert store.find_duplicate("a" * 64) is None
    store.record_failure(node("e" * 32, status=FileStatus.FAILED, error_code=ErrorCode.EMPTY_CONTENT,
                              error_message="No text"))
    assert store.find_duplicate("a" * 64) is None
    store.add_file(node(), chunks(), embed_1024(["a", "b"]))
    found = store.find_duplicate("a" * 64)
    assert found.file_id == "f" * 32 and found.status == FileStatus.INDEXED and found.name == "a.txt"


def test_failed_add_file_rolls_back_everything(store, engine):
    clash = chunks()
    clash[1] = dataclasses.replace(clash[1], ordinal=0)  # same chunk_key twice -> unique violation
    with pytest.raises(StorageError) as exc:
        store.add_file(node(), clash, embed_1024(["a", "b"]))
    assert "unused" not in str(exc.value)
    assert counts(engine) == (0, 0, 0)  # not even the document row survives


def test_wrong_dimension_and_zero_vectors_store_nothing(store, engine):
    with pytest.raises(EmbeddingDimensionError):
        store.add_file(node(), chunks(), np.ones((2, 256), dtype=np.float32))
    with pytest.raises(EmbeddingDimensionError):
        store.add_file(node(), chunks(), np.zeros((2, 1024), dtype=np.float32))
    assert counts(engine) == (0, 0, 0)


def test_a_different_embedding_model_is_refused(store, engine, pg_settings):
    store.add_file(node(), chunks(), embed_1024(["a", "b"]))
    other = PostgresStore(dataclasses.replace(pg_settings, embed_model="other-model"), engine=engine)
    with pytest.raises(StorageError) as exc:
        other.add_file(node("2" * 32, "b" * 64), chunks("2" * 32), embed_1024(["c", "d"]))
    assert "bge-m3" in str(exc.value) and "other-model" in str(exc.value)
    assert counts(engine) == (1, 2, 2)
    same = PostgresStore(pg_settings, engine=engine)
    same.add_file(node("2" * 32, "b" * 64), chunks("2" * 32), embed_1024(["c", "d"]))
    assert counts(engine) == (2, 4, 4)


def test_record_failure_replaces_the_same_attempt_but_keeps_others(store, engine):
    def failed(fid, path="/x/a.txt", sha="d" * 64):
        return node(fid, sha, FileStatus.FAILED, path, error_code=ErrorCode.EMPTY_CONTENT, error_message="m")

    store.record_failure(failed("1" * 32))
    store.record_failure(failed("2" * 32))                       # same path + content: replaces
    store.record_failure(failed("3" * 32, path="/y/other.txt"))  # different path: kept
    store.add_file(node("4" * 32, "d" * 64), chunks("4" * 32), embed_1024(["a", "b"]))  # indexed: never replaced
    store.record_failure(failed("5" * 32))
    with Session(engine) as s:
        ids = {d.file_id[0]: d.status for d in s.execute(select(m.Document)).scalars()}
    assert ids == {"3": "failed", "4": "indexed", "5": "failed"}


def test_record_failure_rejects_indexed_nodes(store):
    with pytest.raises(ValueError):
        store.record_failure(node())


def test_ingest_paths_end_to_end_then_duplicate(store, engine, pg_settings, tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("Quarterly revenue grew twenty percent. " * 5)
    first = ingest_paths([f], pg_settings, embed_1024, store=store)
    assert first.count(FileStatus.INDEXED) == 1
    docs, chunk_rows, emb_rows = counts(engine)
    assert docs == 1 and chunk_rows == emb_rows == first.total_chunks >= 1
    second = ingest_paths([f], pg_settings, embed_1024, store=store)
    assert second.count(FileStatus.DUPLICATE) == 1 and counts(engine) == (docs, chunk_rows, emb_rows)
    assert not pg_settings.index_path.exists() and not pg_settings.manifest_file.exists()  # files untouched


def test_ingest_with_wrong_dimension_fails_cleanly_and_is_recorded(store, engine, pg_settings, tmp_path):
    from tests.conftest import fake_embed

    f = tmp_path / "notes.txt"
    f.write_text("some searchable content here")
    report = ingest_paths([f], pg_settings, fake_embed, store=store)  # 256-d: wrong for PostgreSQL
    outcome = report.outcomes[0]
    assert outcome.status == FileStatus.FAILED and outcome.error_code == ErrorCode.EMBEDDING_FAILED
    with Session(engine) as s:
        assert [d.status for d in s.execute(select(m.Document)).scalars()] == ["failed"]
    assert counts(engine)[1:] == (0, 0)


def _make_users(engine, *emails):
    with Session(engine) as s:
        users = [m.User(email=e, password_hash="hash") for e in emails]
        s.add_all(users)
        s.commit()
        return [u.id for u in users]


def test_find_duplicate_is_scoped_to_the_owner(engine, pg_settings):
    owner_a, owner_b = _make_users(engine, "dup-a@example.com", "dup-b@example.com")
    try:
        store_a = PostgresStore(pg_settings, engine=engine, owner_id=owner_a)
        store_b = PostgresStore(pg_settings, engine=engine, owner_id=owner_b)
        store_a.add_file(node(), chunks(), embed_1024(["a", "b"]))
        assert store_a.find_duplicate("a" * 64).file_id == "f" * 32
        assert store_b.find_duplicate("a" * 64) is None  # another user's file is never "your" duplicate
        assert PostgresStore(pg_settings, engine=engine).find_duplicate("a" * 64) is None  # nor an unowned one's
    finally:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE users, documents CASCADE"))
