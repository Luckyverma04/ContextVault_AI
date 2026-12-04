"""Stage 5: PostgresStore.replace_video_chunks (`embed` on PostgreSQL).

WRITTEN BUT NOT EXECUTED where this was authored (no PostgreSQL available). See
tests/test_storage_postgres_search.py for how to run these against a dedicated test database.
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

from app import cli  # noqa: E402
from app.db import models as m  # noqa: E402
from app.db.vectors import EmbeddingDimensionError  # noqa: E402
from app.ingestion.models import Chunk, FileNode, FileStatus, Locator  # noqa: E402
from app.services import index_store, ollama  # noqa: E402
from app.services.index_store import Index  # noqa: E402
from app.services.transcripts import Transcript, save_transcript  # noqa: E402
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
        conn.execute(text("TRUNCATE chunks CASCADE"))


def video(n, prefix="clip"):
    return [{"chunk_id": i, "title": f"video_{i + 1:02d}", "number": f"{i + 1:02d}", "start": float(i * 10),
             "end": float(i * 10 + 5), "text": f"{prefix} {i} about invoices"} for i in range(n)]


def build_of(records):
    return lambda: Index(records=records, embeddings=index_store.normalise(embed_1024([r["text"] for r in records])))


def counts(engine):
    with Session(engine) as s:
        return tuple(s.execute(select(func.count()).select_from(t)).scalar_one()
                     for t in (m.Document, m.Chunk, m.ChunkEmbedding))


def video_rows(engine):
    with Session(engine) as s:
        return sorted((c.title, c.text) for c in s.execute(select(m.Chunk).where(m.Chunk.file_id.is_(None))).scalars())


def add_document(store, fid="d" * 32, source_type="pdf", n=2):
    node = FileNode(fid, fid, "handbook.pdf", "/x/handbook.pdf", "pdf", 3, fid[0] * 64, FileStatus.INDEXED, chunk_count=n)
    chunks = [Chunk(fid, fid, source_type, "handbook.pdf", f"policy text {i}", Locator(page_start=i + 1, page_end=i + 1), i)
              for i in range(n)]
    store.add_file(node, chunks, embed_1024([c.text for c in chunks]))


def test_first_embed_stores_video_chunks_with_unit_vectors_and_the_model(store, engine):
    assert store.replace_video_chunks(build_of(video(3))) == (3, 0)
    assert counts(engine) == (0, 3, 3)
    with Session(engine) as s:
        row = s.execute(select(m.Chunk).order_by(m.Chunk.chunk_id)).scalars().first()
        assert row.file_id is None and row.chunk_key.startswith("legacy:") and (row.start, row.end) == (0.0, 5.0)
        emb = np.asarray(row.embedding.embedding, dtype=np.float32)
        assert emb.shape == (1024,) and abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4
        assert row.embedding.model == "bge-m3"


def test_re_embedding_replaces_instead_of_duplicating(store, engine):
    store.replace_video_chunks(build_of(video(3)))
    store.replace_video_chunks(build_of(video(2, prefix="new")))
    assert counts(engine) == (0, 2, 2)
    assert all("new" in text_ for _, text_ in video_rows(engine))


def test_ingested_documents_and_their_chunks_survive(store, engine):
    add_document(store)
    with Session(engine) as s:
        before = sorted((c.id, c.chunk_key) for c in s.execute(select(m.Chunk)).scalars())
    assert store.replace_video_chunks(build_of(video(3))) == (3, 2)
    assert store.replace_video_chunks(build_of(video(1))) == (1, 2)
    with Session(engine) as s:
        after = sorted((c.id, c.chunk_key) for c in s.execute(select(m.Chunk).where(m.Chunk.file_id.is_not(None))).scalars())
        assert after == before and s.get(m.Document, "d" * 32).chunk_count == 2
    assert counts(engine) == (1, 3, 3)


def test_uploaded_video_files_are_not_legacy_video(store, engine):
    add_document(store, source_type="video")  # ingested upload: has a file_id, so `embed` must keep it
    store.replace_video_chunks(build_of(video(2)))
    with Session(engine) as s:
        assert s.execute(select(func.count()).select_from(m.Chunk).where(m.Chunk.source_type == "video", m.Chunk.file_id.is_not(None))).scalar_one() == 2


def test_a_failing_build_leaves_existing_video_chunks_untouched(store, engine):
    store.replace_video_chunks(build_of(video(3)))
    before = video_rows(engine)

    def boom():
        raise ollama.OllamaError("Cannot reach Ollama")

    with pytest.raises(ollama.OllamaError):
        store.replace_video_chunks(boom)
    assert video_rows(engine) == before and counts(engine) == (0, 3, 3)


def test_wrong_dimension_is_rejected_before_anything_is_deleted(store, engine):
    store.replace_video_chunks(build_of(video(3)))
    before = video_rows(engine)
    bad = Index(records=video(2), embeddings=np.ones((2, 256), dtype=np.float32))
    with pytest.raises(EmbeddingDimensionError):
        store.replace_video_chunks(lambda: bad)
    zero = Index(records=video(2), embeddings=np.zeros((2, 1024), dtype=np.float32))
    with pytest.raises(EmbeddingDimensionError):
        store.replace_video_chunks(lambda: zero)
    with pytest.raises(ValueError):
        store.replace_video_chunks(lambda: Index(records=video(2), embeddings=np.ones((3, 1024), dtype=np.float32)))
    assert video_rows(engine) == before and counts(engine) == (0, 3, 3)


def test_a_database_error_during_the_swap_rolls_back_the_delete(store, engine):
    store.replace_video_chunks(build_of(video(3)))
    before = video_rows(engine)
    poisoned = video(2)
    poisoned[1]["text"] = "contains a NUL \x00 byte that PostgreSQL text columns reject"
    with pytest.raises(StorageError) as exc:
        store.replace_video_chunks(build_of(poisoned))
    assert "unused" not in str(exc.value)
    assert video_rows(engine) == before and counts(engine) == (0, 3, 3)  # old chunks AND embeddings still there


def test_a_model_mismatch_with_kept_chunks_is_refused_before_embedding(store, engine, pg_settings):
    add_document(store)
    other = PostgresStore(dataclasses.replace(pg_settings, embed_model="other-model"), engine=engine)
    called = []
    with pytest.raises(StorageError) as exc:
        other.replace_video_chunks(lambda: called.append(1) or build_of(video(1))())
    assert "bge-m3" in str(exc.value) and not called  # the slow embedding never started
    assert counts(engine) == (1, 2, 2)


def test_re_embedding_with_a_new_model_is_allowed_when_only_video_exists(store, engine, pg_settings):
    store.replace_video_chunks(build_of(video(2)))
    other = PostgresStore(dataclasses.replace(pg_settings, embed_model="other-model"), engine=engine)
    assert other.replace_video_chunks(build_of(video(2))) == (2, 0)
    with Session(engine) as s:
        assert {r for r in s.execute(select(m.ChunkEmbedding.model)).scalars()} == {"other-model"}


def test_unmigrated_database_is_reported_before_embedding(pg_settings):
    called = []
    with schema_engine(migrate=False) as empty:
        with pytest.raises(StorageError) as exc:
            PostgresStore(pg_settings, engine=empty).replace_video_chunks(lambda: called.append(1))
    assert "python -m app.db init" in str(exc.value) and not called


def test_no_orphan_embeddings_remain(store, engine):
    store.replace_video_chunks(build_of(video(4)))
    store.replace_video_chunks(build_of(video(2)))
    with engine.connect() as conn:
        orphans = conn.execute(text("SELECT count(*) FROM chunk_embeddings e LEFT JOIN chunks c ON c.id = e.chunk_pk WHERE c.id IS NULL")).scalar_one()
    assert orphans == 0


def test_embed_cli_on_postgres_keeps_documents(monkeypatch, store, engine, pg_settings, capsys):
    add_document(store)
    save_transcript(Transcript("video_05", "05", [{"start": 0, "end": 5, "text": "customers reported slow checkout"}], ""),
                    pg_settings.transcripts_dir)
    monkeypatch.setattr(cli, "get_settings", lambda: pg_settings)
    monkeypatch.setattr(cli, "get_store", lambda s: store)
    monkeypatch.setattr(ollama, "embed_texts", embed_1024)
    assert cli.main(["embed"]) == 0
    out = capsys.readouterr().out
    assert "Indexed 1 chunks from 1 videos" in out and "Kept 2 chunk(s) from ingested documents." in out
    assert counts(engine) == (1, 3, 3) and not pg_settings.index_path.exists()  # nothing written to the file backend
