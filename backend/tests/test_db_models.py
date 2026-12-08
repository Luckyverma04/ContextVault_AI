"""Model definitions, record round-trips and embedding validation (no database needed)."""
import numpy as np
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("pgvector")

from sqlalchemy import inspect
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.schema import CreateIndex, CreateTable

from app.db.base import Base
from app.db.models import (
    AiCallTelemetry, AuditEvent, Chunk, ChunkEmbedding, Conversation, Document, DocumentShare,
    Message, SemanticCacheEntry, SystemSetting, UploadJob, User,
)
from app.db.vectors import EMBEDDING_DIM, EmbeddingDimensionError, validate_embedding
from app.ingestion.models import Chunk as IngestChunk
from app.ingestion.models import FileNode, FileStatus, Locator
from tests.conftest import fake_embed


def ddl(table):
    return str(CreateTable(table).compile(dialect=postgresql.dialect()))


def index_ddl(table, name):
    index = next(i for i in table.indexes if i.name == name)
    return str(CreateIndex(index).compile(dialect=postgresql.dialect()))


def test_tables_registered():
    assert set(Base.metadata.tables) == {
        "users", "documents", "chunks", "chunk_embeddings", "conversations", "messages", "audit_events",
        "upload_jobs", "semantic_cache_entries", "system_settings", "document_shares", "ai_call_telemetry",
    }


def test_history_and_audit_models_are_owner_scoped_and_safe():
    assert Conversation.__table__.c.owner_id.nullable
    assert Message.__table__.c.content.nullable is False
    assert AuditEvent.__table__.c.metadata.nullable is False
    assert any(c.name.endswith("messages_role") for c in Message.__table__.constraints)
    assert any(c.name.endswith("audit_events_action_nonempty") for c in AuditEvent.__table__.constraints)


def test_upload_job_model_tracks_resumable_status_safely():
    assert UploadJob.__table__.c.owner_id.nullable
    assert UploadJob.__table__.c.bytes_received.server_default.arg.text == "0"
    assert UploadJob.__table__.c.multipart_parts.nullable is False
    assert any(c.name.endswith("ck_upload_jobs_status") for c in UploadJob.__table__.constraints)
    assert any(i.name == "ix_upload_jobs_owner_status" for i in UploadJob.__table__.indexes)


def test_semantic_cache_is_owner_scoped_and_vector_backed():
    assert not SemanticCacheEntry.__table__.c.owner_id.nullable
    assert "VECTOR(1024)" in ddl(SemanticCacheEntry.__table__).upper()
    assert any(i.name == "ix_semantic_cache_owner_fingerprint" for i in SemanticCacheEntry.__table__.indexes)


def test_user_model_has_uuid_identity_and_authentication_foundation():
    assert str(User.__table__.c.id.type).upper().startswith("UUID")
    assert not User.__table__.c.password_hash.nullable
    assert any(c.name == "uq_users_email" for c in User.__table__.constraints)


def test_ownership_is_nullable_and_chunk_key_constraint_is_unchanged():
    assert Document.__table__.c.owner_id.nullable
    assert Chunk.__table__.c.owner_id.nullable
    assert any(c.name == "uq_chunks_chunk_key" for c in Chunk.__table__.constraints)


def test_embedding_dimension_is_1024_in_ddl():
    assert EMBEDDING_DIM == 1024
    assert "VECTOR(1024)" in ddl(ChunkEmbedding.__table__).upper()


def test_chunk_columns_preserve_record_keys():
    cols = set(Chunk.__table__.columns.keys())
    assert {"chunk_id", "title", "number", "start", "end", "text", "chunk_key", "file_id",
            "root_file_id", "source_type", "locator"} <= cols
    assert '"end"' in ddl(Chunk.__table__)  # reserved word is quoted


def test_jsonb_columns():
    for table, names in ((Chunk.__table__, ("locator", "metadata")), (Document.__table__, ("warnings", "metadata"))):
        for name in names:
            assert isinstance(table.c[name].type, JSONB)


def test_full_text_column_is_generated():
    sql = ddl(Chunk.__table__)
    assert "TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, text)) STORED" in sql


def test_expected_indexes_exist():
    chunk_indexes = {i.name for i in Chunk.__table__.indexes}
    assert {"ix_chunks_file_id", "ix_chunks_root_file_id", "ix_chunks_source_type",
            "ix_chunks_text_search", "ix_chunks_locator", "ix_chunks_metadata"} <= chunk_indexes
    assert "USING gin (text_search)" in index_ddl(Chunk.__table__, "ix_chunks_text_search")
    hnsw = index_ddl(ChunkEmbedding.__table__, "ix_chunk_embeddings_embedding_hnsw")
    assert "USING hnsw (embedding vector_cosine_ops)" in hnsw and "m = 16" in hnsw
    assert {"ix_documents_sha256", "ix_documents_root_file_id", "ix_documents_status"} <= {
        i.name for i in Document.__table__.indexes}


def test_chunk_key_is_unique_and_foreign_keys_cascade():
    assert any(c.name == "uq_chunks_chunk_key" for c in Chunk.__table__.constraints)
    cascade_fks = [
        fk for table in (Chunk.__table__, ChunkEmbedding.__table__, Document.__table__)
        for fk in table.foreign_keys
        if fk.constraint.name not in {"fk_documents_owner_id_users", "fk_chunks_owner_id_users"}
    ]
    assert all(fk.ondelete == "CASCADE" for fk in cascade_fks)
    owner_fks = {
        fk.constraint.name: fk.ondelete
        for table in (Document.__table__, Chunk.__table__)
        for fk in table.foreign_keys
        if fk.constraint.name in {"fk_documents_owner_id_users", "fk_chunks_owner_id_users"}
    }
    assert owner_fks == {
        "fk_documents_owner_id_users": "SET NULL",
        "fk_chunks_owner_id_users": "SET NULL",
    }


def test_mapper_configures():
    inspect(Chunk), inspect(Document), inspect(ChunkEmbedding)  # raises if relationships are broken


# ---- record compatibility ----------------------------------------------------------------
def legacy_record():
    return {"chunk_id": 3, "title": "video_01", "number": "01", "start": 0.0, "end": 12.5, "text": "hello"}


def ingested_record():
    chunk = IngestChunk(file_id="f" * 32, root_file_id="r" * 32, source_type="pdf", title="doc.pdf",
                        text="some text", locator=Locator(page_start=2, page_end=3, section="Intro"), ordinal=4)
    return chunk.to_record(7)


def test_legacy_record_round_trips_exactly():
    assert Chunk.from_record(legacy_record()).to_record() == legacy_record()


def test_ingested_record_round_trips_exactly():
    record = ingested_record()
    assert set(record) == {"chunk_id", "title", "number", "start", "end", "text", "chunk_key", "file_id",
                           "root_file_id", "source_type", "locator"}
    assert Chunk.from_record(record).to_record() == record


def test_timed_record_round_trips():
    chunk = IngestChunk("a" * 32, "a" * 32, "audio", "talk.mp3", "words", Locator(time_start=5.0, time_end=9.5), 0)
    record = chunk.to_record(0)
    assert Chunk.from_record(record).to_record() == record


def test_to_record_chunk_id_override_and_fallback():
    row = Chunk.from_record(legacy_record())
    assert row.to_record(99)["chunk_id"] == 99
    row.chunk_id, row.id = None, 41
    assert row.to_record()["chunk_id"] == 41


def test_unknown_record_keys_are_kept_in_metadata_not_dropped():
    row = Chunk.from_record(dict(legacy_record(), speaker="A"))
    assert row.extra_metadata == {"speaker": "A"}
    assert "speaker" not in row.to_record()


def test_document_round_trips_file_node():
    node = FileNode(file_id="a" * 32, root_file_id="a" * 32, name="x.pdf", source_path="/tmp/x.pdf",
                    source_type="pdf", size_bytes=10, sha256="0" * 64, status=FileStatus.INDEXED,
                    chunk_count=2, warnings=["w"], ingested_at="2026-01-02T03:04:05+00:00")
    assert Document.from_dict(node.to_dict()).to_dict() == node.to_dict()


def test_document_rejects_unknown_status():
    data = {"file_id": "a", "root_file_id": "a", "name": "n", "source_type": "pdf", "sha256": "0", "status": "weird"}
    with pytest.raises(ValueError):
        Document.from_dict(data)


# ---- embedding validation ----------------------------------------------------------------
def test_accepts_1024_dims_list_and_array():
    assert len(validate_embedding([0.1] * 1024)) == 1024
    assert len(validate_embedding(np.ones(1024, dtype=np.float32))) == 1024


@pytest.mark.parametrize("dim", [0, 1, 256, 1023, 1025, 2048])
def test_rejects_wrong_dimensions(dim):
    with pytest.raises(EmbeddingDimensionError, match="1024"):
        validate_embedding([0.0] * dim)


def test_fake_256_dim_test_embeddings_are_rejected_by_postgres_path_only():
    fake = fake_embed(["hello world"])[0]
    assert fake.shape == (256,)  # the file-backend test helper is untouched
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(fake)


@pytest.mark.parametrize("bad", [[float("nan")] + [0.0] * 1023, [float("inf")] + [0.0] * 1023,
                                 np.zeros((2, 512)), ["a"] * 1024, None])
def test_rejects_non_finite_non_1d_and_non_numeric(bad):
    with pytest.raises(EmbeddingDimensionError):
        validate_embedding(bad)


def test_model_validator_runs_on_assignment():
    row = ChunkEmbedding(embedding=[0.0] * 1024)
    assert len(row.embedding) == 1024
    with pytest.raises(EmbeddingDimensionError):
        ChunkEmbedding(embedding=[0.0] * 256)

