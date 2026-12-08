"""SQLAlchemy models: documents, chunks and chunk embeddings.

`Chunk.to_record()` / `Chunk.from_record()` round-trip the exact chunk record dict the file
backend uses (chunk_id, title, number, start, end, text and, for ingested files, chunk_key,
file_id, root_file_id, source_type, locator), so retrieval code can stay backend-agnostic.
`Document.to_dict()` / `from_dict()` mirror `FileNode.to_dict()` from the JSON manifest.

Notes on the schema:
* `chunks.id` is the database primary key. `chunks.chunk_id` stores the record's `chunk_id`
  value as given (the file backend uses the row position); it is informational and not unique.
* `root_file_id` has no foreign key: a root document is its own root, and a FK would force an
  insert order for nested files. `file_id` and `parent_file_id` do have foreign keys.
* `start` and `end` keep the record key names. `end` is an SQL reserved word; SQLAlchemy quotes
  it automatically, but raw SQL needs `"end"`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import uuid
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text as sql_text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates
from pgvector.sqlalchemy import Vector

from app.db.base import Base
from app.db.vectors import EMBEDDING_DIM, validate_embedding
from app.ingestion.models import FileStatus

# Full-text search configuration. "simple" does no stemming or stop-word removal, which keeps
# search predictable for mixed-language content (transcripts, Hindi/English documents).
FTS_CONFIG = "simple"

_CHUNK_RECORD_CORE = ("chunk_id", "title", "number", "start", "end", "text")
_CHUNK_RECORD_EXTENDED = ("chunk_key", "file_id", "root_file_id", "source_type", "locator")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Application identity and authentication foundation.

    Ownership is introduced in migration 0002 as nullable so existing rows are not
    silently claimed. Password verification and request authentication are later
    phases; this model stores only the password hash produced by that layer.
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=sql_text("gen_random_uuid()")
    )
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=sql_text("true")
    )
    is_admin: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sql_text("false")
    )
    token_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=sql_text("0"))
    failed_login_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=sql_text("0"))
    locked_until: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now(), onupdate=_utcnow
    )

    documents: Mapped[list["Document"]] = relationship(back_populates="owner", viewonly=True)
    chunks: Mapped[list["Chunk"]] = relationship(back_populates="owner", viewonly=True)

    __table_args__ = (
        UniqueConstraint("email", name="uq_users_email"),
        CheckConstraint("token_version >= 0", name="ck_users_token_version_nonnegative"),
        CheckConstraint("failed_login_count >= 0", name="ck_users_failed_login_count_nonnegative"),
        Index("ix_users_email", "email"),
    )


class Conversation(Base):
    """A user's persisted question-and-answer history."""

    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=sql_text("gen_random_uuid()")
    )
    owner_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", name="fk_conversations_owner_id_users", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(Text, nullable=False, default="New conversation", server_default="New conversation")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now(), onupdate=_utcnow
    )

    messages: Mapped[list["Message"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")

    __table_args__ = (Index("ix_conversations_owner_id", "owner_id"),)


class Message(Base):
    """One persisted user question or assistant answer."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", name="fk_messages_conversation_id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list] = mapped_column(JSONB, nullable=False, default=list, server_default=sql_text("'[]'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name="ck_messages_role"),
        Index("ix_messages_conversation_created_at", "conversation_id", "created_at"),
    )


class AuditEvent(Base):
    """Privacy-safe activity footprint; never store passwords, tokens, or raw file content here."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    actor_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", name="fk_audit_events_actor_user_id_users", ondelete="SET NULL"), nullable=True
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    details: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    request_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint("length(trim(action)) > 0", name="ck_audit_events_action_nonempty"),
        Index("ix_audit_events_actor_created_at", "actor_user_id", "created_at"),
        Index("ix_audit_events_resource", "resource_type", "resource_id"),
    )


class UploadJob(Base):
    """Durable state for a resumable Phase 5 upload and its background processing."""

    __tablename__ = "upload_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=sql_text("gen_random_uuid()")
    )
    owner_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", name="fk_upload_jobs_owner_id_users", ondelete="SET NULL"), nullable=True
    )
    object_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    original_name: Mapped[str] = mapped_column(Text, nullable=False)
    content_type: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    bytes_received: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default=sql_text("0"))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="UPLOADING", server_default=sql_text("'UPLOADING'"))
    multipart_upload_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    multipart_parts: Mapped[list] = mapped_column(JSONB, nullable=False, default=list, server_default=sql_text("'[]'::jsonb"))
    engine_mode: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    processing_metadata: Mapped[dict] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now(), onupdate=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint("size_bytes >= 0", name="ck_upload_jobs_size_nonnegative"),
        CheckConstraint("bytes_received >= 0 AND bytes_received <= size_bytes", name="ck_upload_jobs_bytes_valid"),
        CheckConstraint("status IN ('UPLOADING','UPLOADED','PROCESSING','READY','FAILED')", name="ck_upload_jobs_status"),
        Index("ix_upload_jobs_owner_status", "owner_id", "status"),
        Index("ix_upload_jobs_updated_at", "updated_at"),
    )


class SemanticCacheEntry(Base):
    """A user-scoped answer reusable for a semantically similar question."""

    __tablename__ = "semantic_cache_entries"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", name="fk_semantic_cache_owner_id_users", ondelete="CASCADE"), nullable=False
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    question_embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    grounded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default=sql_text("true"))
    sources: Mapped[list] = mapped_column(JSONB, nullable=False, default=list, server_default=sql_text("'[]'::jsonb"))
    retrieved_sources: Mapped[list] = mapped_column(JSONB, nullable=False, default=list, server_default=sql_text("'[]'::jsonb"))
    knowledge_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("ix_semantic_cache_owner_fingerprint", "owner_id", "knowledge_fingerprint"),
        Index(
            "ix_semantic_cache_question_embedding_hnsw",
            "question_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"question_embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )


class Document(Base):
    """One file known to the system (a root upload or an extracted child); mirrors `FileNode`."""

    __tablename__ = "documents"

    file_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    root_file_id: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_file_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=FileStatus.PENDING.value)
    depth: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_code: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    warnings: Mapped[list] = mapped_column(
        JSONB, nullable=False, default=list, server_default=sql_text("'[]'::jsonb")
    )
    extra_metadata: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now(), onupdate=_utcnow
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True,
        foreign_keys="Chunk.file_id",
    )
    owner: Mapped[Optional[User]] = relationship(back_populates="documents", viewonly=True)

    __table_args__ = (
        CheckConstraint(
            "status IN ({})".format(", ".join(f"'{s.value}'" for s in FileStatus)), name="status_valid"
        ),
        CheckConstraint("depth >= 0", name="depth_nonnegative"),
        CheckConstraint("size_bytes >= 0", name="size_nonnegative"),
        CheckConstraint("chunk_count >= 0", name="chunk_count_nonnegative"),
        ForeignKeyConstraint(
            ["owner_id"], ["users.id"], name="fk_documents_owner_id_users", ondelete="SET NULL"
        ),
        ForeignKeyConstraint(
            ["owner_id", "parent_file_id"],
            ["documents.owner_id", "documents.file_id"],
            name="fk_documents_parent_owner_file",
            ondelete="CASCADE",
        ),
        UniqueConstraint("owner_id", "file_id", name="uq_documents_owner_file_id"),
        Index("ix_documents_owner_id", "owner_id"),
        Index("ix_documents_root_file_id", "root_file_id"),
        Index("ix_documents_parent_file_id", "parent_file_id"),
        Index("ix_documents_sha256", "sha256"),
        Index("ix_documents_status", "status"),
    )

    # ---- manifest compatibility ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Same keys and value types as `FileNode.to_dict()` (`ingested_at` is an ISO-8601 string)."""
        ingested = self.ingested_at
        return {
            "file_id": self.file_id,
            "root_file_id": self.root_file_id,
            "name": self.name,
            "source_path": self.source_path,
            "source_type": self.source_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "status": self.status,
            "parent_file_id": self.parent_file_id,
            "depth": self.depth,
            "chunk_count": self.chunk_count,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "warnings": list(self.warnings or []),
            "ingested_at": ingested.replace(microsecond=0).isoformat() if ingested else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        """Build an (unattached) Document from a `FileNode.to_dict()` payload; unknown keys are ignored."""
        status = FileStatus(data["status"]).value  # validates the value
        ingested = data.get("ingested_at")
        return cls(
            file_id=data["file_id"],
            root_file_id=data["root_file_id"],
            parent_file_id=data.get("parent_file_id"),
            name=data["name"],
            source_path=data.get("source_path", ""),
            source_type=data["source_type"],
            size_bytes=int(data.get("size_bytes", 0)),
            sha256=data["sha256"],
            status=status,
            depth=int(data.get("depth", 0)),
            chunk_count=int(data.get("chunk_count", 0)),
            error_code=data.get("error_code"),
            error_message=data.get("error_message"),
            warnings=list(data.get("warnings") or []),
            ingested_at=datetime.fromisoformat(ingested) if ingested else _utcnow(),
        )


class Chunk(Base):
    """A searchable passage. Column names match the chunk record keys."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=False), primary_key=True)
    chunk_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    owner_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    file_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    root_file_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    chunk_key: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    number: Mapped[str] = mapped_column(Text, nullable=False, default="")
    start: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    end: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    locator: Mapped[dict] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    extra_metadata: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    # Generated from `text`; backs the GIN full-text index. Never written by the application.
    text_search: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(f"to_tsvector('{FTS_CONFIG}'::regconfig, text)", persisted=True),
        nullable=True,
        deferred=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    document: Mapped[Optional[Document]] = relationship(back_populates="chunks", foreign_keys=[file_id])
    owner: Mapped[Optional[User]] = relationship(back_populates="chunks", viewonly=True)
    embedding: Mapped[Optional["ChunkEmbedding"]] = relationship(
        back_populates="chunk", cascade="all, delete-orphan", passive_deletes=True, uselist=False
    )

    __table_args__ = (
        # Postgres allows many NULLs in a unique index, so legacy records (no chunk_key) are fine.
        UniqueConstraint("chunk_key", name="uq_chunks_chunk_key"),
        ForeignKeyConstraint(
            ["owner_id"], ["users.id"], name="fk_chunks_owner_id_users", ondelete="SET NULL"
        ),
        ForeignKeyConstraint(
            ["file_id"], ["documents.file_id"], name="fk_chunks_file_id_documents", ondelete="CASCADE"
        ),
        ForeignKeyConstraint(
            ["owner_id", "file_id"],
            ["documents.owner_id", "documents.file_id"],
            name="fk_chunks_owner_file_documents",
            ondelete="CASCADE",
        ),
        Index("ix_chunks_owner_id", "owner_id"),
        Index("ix_chunks_file_id", "file_id"),
        Index("ix_chunks_root_file_id", "root_file_id"),
        Index("ix_chunks_source_type", "source_type"),
        Index("ix_chunks_text_search", "text_search", postgresql_using="gin"),
        Index("ix_chunks_locator", "locator", postgresql_using="gin", postgresql_ops={"locator": "jsonb_path_ops"}),
        Index(
            "ix_chunks_metadata",
            "metadata",
            postgresql_using="gin",
            postgresql_ops={"metadata": "jsonb_path_ops"},
        ),
    )

    # ---- index-record compatibility -----------------------------------------------------
    def to_record(self, chunk_id: Optional[int] = None) -> dict[str, Any]:
        """The chunk record dict the file backend uses.

        Legacy video records have six keys; records from `ingest` also carry chunk_key, file_id,
        root_file_id, source_type and locator. The shape follows what this row holds, so a record
        loaded with `from_record` converts back unchanged. `extra_metadata` is not part of the
        record and is not emitted.
        """
        if chunk_id is None:
            chunk_id = self.chunk_id if self.chunk_id is not None else self.id
        record: dict[str, Any] = {
            "chunk_id": chunk_id,
            "title": self.title,
            "number": self.number,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }
        extended = bool(self.locator) or any(
            getattr(self, key) is not None for key in ("chunk_key", "file_id", "root_file_id", "source_type")
        )
        if extended:
            record.update(
                {
                    "chunk_key": self.chunk_key,
                    "file_id": self.file_id,
                    "root_file_id": self.root_file_id,
                    "source_type": self.source_type,
                    "locator": dict(self.locator or {}),
                }
            )
        return record

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Chunk":
        """Build an (unattached) Chunk from an index record. Keys that are not part of the record
        structure are kept in `extra_metadata` rather than dropped."""
        known = set(_CHUNK_RECORD_CORE) | set(_CHUNK_RECORD_EXTENDED)
        return cls(
            chunk_id=record.get("chunk_id"),
            title=record["title"],
            number=str(record.get("number", "")),
            start=float(record.get("start", 0.0)),
            end=float(record.get("end", 0.0)),
            text=record["text"],
            chunk_key=record.get("chunk_key"),
            file_id=record.get("file_id"),
            root_file_id=record.get("root_file_id"),
            source_type=record.get("source_type"),
            locator=dict(record.get("locator") or {}),
            extra_metadata={k: v for k, v in record.items() if k not in known},
        )


class ChunkEmbedding(Base):
    """The vector for one chunk (one row per chunk). Always `EMBEDDING_DIM` (1024) dimensions."""

    __tablename__ = "chunk_embeddings"

    chunk_pk: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True, autoincrement=False
    )
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    chunk: Mapped[Chunk] = relationship(back_populates="embedding")

    __table_args__ = (
        # Cosine distance, matching the cosine similarity the file backend ranks by.
        Index(
            "ix_chunk_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    @validates("embedding")
    def _validate_embedding(self, _key: str, value: Any) -> list[float]:
        return validate_embedding(value)


class SystemSetting(Base):
    """Encrypted key-value configuration persisted in PostgreSQL (API keys, model rests, daily limits)."""

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    encrypted_value: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    updated_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", name="fk_system_settings_updated_by_users", ondelete="SET NULL"), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now(), onupdate=_utcnow
    )


class DocumentShare(Base):
    """Granular per-document and per-subject-deck collaborator roles (viewer / editor)."""

    __tablename__ = "document_shares"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    file_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.file_id", name="fk_document_shares_file_id_documents", ondelete="CASCADE"), nullable=False
    )
    shared_with_email: Mapped[str] = mapped_column(String(320), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default="viewer", server_default="viewer")
    granted_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", name="fk_document_shares_granted_by_users", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint("role IN ('viewer', 'editor')", name="ck_document_shares_role"),
        UniqueConstraint("file_id", "shared_with_email", name="uq_document_shares_file_email"),
        Index("ix_document_shares_file_id", "file_id"),
        Index("ix_document_shares_email", "shared_with_email"),
    )


class AiCallTelemetry(Base):
    """Per-call AI latency, token, fallback, and error-classification telemetry."""

    __tablename__ = "ai_call_telemetry"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    actor_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", name="fk_ai_call_telemetry_actor_user_id_users", ondelete="SET NULL"), nullable=True
    )
    resource_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    step: Mapped[str] = mapped_column(String(64), nullable=False)
    engine_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="cloud", server_default="cloud")
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ok", server_default="ok")
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=sql_text("0"))
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=sql_text("0"))
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=sql_text("false"))
    error_kind: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint("status IN ('ok', 'error')", name="ck_ai_call_telemetry_status"),
        CheckConstraint("duration_ms >= 0", name="ck_ai_call_telemetry_duration_nonneg"),
        CheckConstraint("token_count >= 0", name="ck_ai_call_telemetry_tokens_nonneg"),
        Index("ix_ai_call_telemetry_created_at", "created_at"),
        Index("ix_ai_call_telemetry_actor_created_at", "actor_user_id", "created_at"),
    )
