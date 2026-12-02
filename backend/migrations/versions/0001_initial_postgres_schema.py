"""Initial PostgreSQL schema: documents, chunks, chunk_embeddings (pgvector).

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-02
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIM = 1024  # bge-m3; changing it needs a new migration and re-embedding


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("file_id", sa.String(64), nullable=False),
        sa.Column("root_file_id", sa.String(64), nullable=False),
        sa.Column("parent_file_id", sa.String(64), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=False),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("depth", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(32), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("warnings", postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column("metadata", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("file_id", name="pk_documents"),
        sa.ForeignKeyConstraint(
            ["parent_file_id"], ["documents.file_id"], name="fk_documents_parent_file_id_documents", ondelete="CASCADE"
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'indexed', 'duplicate', 'skipped', 'failed')", name="ck_documents_status_valid"
        ),
        sa.CheckConstraint("depth >= 0", name="ck_documents_depth_nonnegative"),
        sa.CheckConstraint("size_bytes >= 0", name="ck_documents_size_nonnegative"),
        sa.CheckConstraint("chunk_count >= 0", name="ck_documents_chunk_count_nonnegative"),
    )
    op.create_index("ix_documents_root_file_id", "documents", ["root_file_id"])
    op.create_index("ix_documents_parent_file_id", "documents", ["parent_file_id"])
    op.create_index("ix_documents_sha256", "documents", ["sha256"])
    op.create_index("ix_documents_status", "documents", ["status"])

    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("chunk_id", sa.Integer(), nullable=True),
        sa.Column("file_id", sa.String(64), nullable=True),
        sa.Column("root_file_id", sa.String(64), nullable=True),
        sa.Column("chunk_key", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("number", sa.Text(), nullable=False),
        sa.Column("start", sa.Float(), nullable=False),
        sa.Column("end", sa.Float(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("source_type", sa.String(32), nullable=True),
        sa.Column("locator", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("metadata", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column(
            "text_search",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('simple'::regconfig, text)", persisted=True),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_chunks"),
        sa.ForeignKeyConstraint(["file_id"], ["documents.file_id"], name="fk_chunks_file_id_documents", ondelete="CASCADE"),
        sa.UniqueConstraint("chunk_key", name="uq_chunks_chunk_key"),
    )
    op.create_index("ix_chunks_file_id", "chunks", ["file_id"])
    op.create_index("ix_chunks_root_file_id", "chunks", ["root_file_id"])
    op.create_index("ix_chunks_source_type", "chunks", ["source_type"])
    op.create_index("ix_chunks_text_search", "chunks", ["text_search"], postgresql_using="gin")
    op.create_index(
        "ix_chunks_locator", "chunks", ["locator"], postgresql_using="gin", postgresql_ops={"locator": "jsonb_path_ops"}
    )
    op.create_index(
        "ix_chunks_metadata",
        "chunks",
        ["metadata"],
        postgresql_using="gin",
        postgresql_ops={"metadata": "jsonb_path_ops"},
    )

    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_pk", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column("model", sa.String(128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("chunk_pk", name="pk_chunk_embeddings"),
        sa.ForeignKeyConstraint(
            ["chunk_pk"], ["chunks.id"], name="fk_chunk_embeddings_chunk_pk_chunks", ondelete="CASCADE"
        ),
    )
    op.create_index(
        "ix_chunk_embeddings_embedding_hnsw",
        "chunk_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
    )


def downgrade() -> None:
    # The `vector` extension is intentionally left installed: it may be shared with other schemas.
    op.drop_table("chunk_embeddings")
    op.drop_table("chunks")
    op.drop_table("documents")
