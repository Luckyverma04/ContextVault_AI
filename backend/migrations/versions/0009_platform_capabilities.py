"""Add encrypted system settings, document shares, and AI call telemetry tables."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0009_platform_capabilities"
down_revision: Union[str, None] = "0008_upload_processing_checkpoint"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "system_settings",
        sa.Column("key", sa.String(length=64), primary_key=True, nullable=False),
        sa.Column("encrypted_value", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "updated_by",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", name="fk_system_settings_updated_by_users", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "document_shares",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True, nullable=False),
        sa.Column(
            "file_id",
            sa.String(length=64),
            sa.ForeignKey("documents.file_id", name="fk_document_shares_file_id_documents", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("shared_with_email", sa.String(length=320), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False, server_default="viewer"),
        sa.Column(
            "granted_by",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", name="fk_document_shares_granted_by_users", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("role IN ('viewer', 'editor')", name="ck_document_shares_role"),
        sa.UniqueConstraint("file_id", "shared_with_email", name="uq_document_shares_file_email"),
    )
    op.create_index("ix_document_shares_file_id", "document_shares", ["file_id"])
    op.create_index("ix_document_shares_email", "document_shares", ["shared_with_email"])

    op.create_table(
        "ai_call_telemetry",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True, nullable=False),
        sa.Column(
            "actor_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", name="fk_ai_call_telemetry_actor_user_id_users", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("resource_id", sa.String(length=128), nullable=True),
        sa.Column("step", sa.String(length=64), nullable=False),
        sa.Column("engine_tier", sa.String(length=32), nullable=False, server_default="cloud"),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="ok"),
        sa.Column("duration_ms", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("fallback_used", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("error_kind", sa.String(length=32), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("status IN ('ok', 'error')", name="ck_ai_call_telemetry_status"),
        sa.CheckConstraint("duration_ms >= 0", name="ck_ai_call_telemetry_duration_nonneg"),
        sa.CheckConstraint("token_count >= 0", name="ck_ai_call_telemetry_tokens_nonneg"),
    )
    op.create_index("ix_ai_call_telemetry_created_at", "ai_call_telemetry", ["created_at"])
    op.create_index("ix_ai_call_telemetry_actor_created_at", "ai_call_telemetry", ["actor_user_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_ai_call_telemetry_actor_created_at", table_name="ai_call_telemetry")
    op.drop_index("ix_ai_call_telemetry_created_at", table_name="ai_call_telemetry")
    op.drop_table("ai_call_telemetry")

    op.drop_index("ix_document_shares_email", table_name="document_shares")
    op.drop_index("ix_document_shares_file_id", table_name="document_shares")
    op.drop_table("document_shares")

    op.drop_table("system_settings")
