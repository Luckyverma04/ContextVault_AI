"""Add durable Phase 5 upload jobs and resumable multipart state."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0005_upload_jobs"
down_revision: Union[str, None] = "0004_history_and_audit"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "upload_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("object_key", sa.Text(), nullable=False),
        sa.Column("original_name", sa.Text(), nullable=False),
        sa.Column("content_type", sa.String(length=255), nullable=True),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("bytes_received", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("status", sa.String(length=16), server_default=sa.text("'UPLOADING'"), nullable=False),
        sa.Column("multipart_upload_id", sa.Text(), nullable=True),
        sa.Column("multipart_parts", postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("size_bytes >= 0", name="ck_upload_jobs_size_nonnegative"),
        sa.CheckConstraint("bytes_received >= 0 AND bytes_received <= size_bytes", name="ck_upload_jobs_bytes_valid"),
        sa.CheckConstraint("status IN ('UPLOADING','UPLOADED','PROCESSING','READY','FAILED')", name="ck_upload_jobs_status"),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], name="fk_upload_jobs_owner_id_users", ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("object_key", name="uq_upload_jobs_object_key"),
    )
    op.create_index("ix_upload_jobs_owner_status", "upload_jobs", ["owner_id", "status"])
    op.create_index("ix_upload_jobs_updated_at", "upload_jobs", ["updated_at"])


def downgrade() -> None:
    op.drop_index("ix_upload_jobs_updated_at", table_name="upload_jobs")
    op.drop_index("ix_upload_jobs_owner_status", table_name="upload_jobs")
    op.drop_table("upload_jobs")
