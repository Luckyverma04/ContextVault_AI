. : AuthorizationManager check failed.
At line:1 char:3
+ . 'C:\Users\Lucky\OneDrive\Documents\WindowsPowerShell\profile.ps1'
+   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : SecurityError: (:) [], PSSecurityException
    + FullyQualifiedErrorId : UnauthorizedAccess
"""Add the Phase 4A-1 multi-user database foundation.

Ownership is deliberately nullable in this migration. Existing documents and chunks
must be explicitly claimed by a later workflow before ownership becomes mandatory.

Revision ID: 0002_multi_user_foundation
Revises: 0001_initial
Create Date: 2026-12-05
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0002_multi_user_foundation"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _ensure_roles() -> None:
    """Create inert role principals without granting application privileges yet."""
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'contextvault_owner') THEN
                CREATE ROLE contextvault_owner NOLOGIN;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'contextvault_app') THEN
                CREATE ROLE contextvault_app NOLOGIN;
            END IF;
        END
        $$;
        """
    )


def upgrade() -> None:
    _ensure_roles()
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

    op.create_table(
        "users",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("is_admin", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
        sa.UniqueConstraint("email", name="uq_users_email"),
    )
    op.create_index("ix_users_email", "users", ["email"])

    op.add_column("documents", sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column("chunks", sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=True))

    # Replace the single-column child FKs with owner-aware FKs. A NULL owner keeps
    # legacy rows valid; once both sides are owned, PostgreSQL enforces the match.
    op.drop_constraint("fk_documents_parent_file_id_documents", "documents", type_="foreignkey")

    op.create_foreign_key(
        "fk_documents_owner_id_users", "documents", "users", ["owner_id"], ["id"], ondelete="SET NULL"
    )
    op.create_foreign_key(
        "fk_chunks_owner_id_users", "chunks", "users", ["owner_id"], ["id"], ondelete="SET NULL"
    )
    op.create_unique_constraint("uq_documents_owner_file_id", "documents", ["owner_id", "file_id"])
    op.create_foreign_key(
        "fk_documents_parent_owner_file",
        "documents",
        "documents",
        ["owner_id", "parent_file_id"],
        ["owner_id", "file_id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_chunks_owner_file_documents",
        "chunks",
        "documents",
        ["owner_id", "file_id"],
        ["owner_id", "file_id"],
        ondelete="CASCADE",
    )
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])
    op.create_index("ix_chunks_owner_id", "chunks", ["owner_id"])


def downgrade() -> None:
    # Never drop or reassign user data during downgrade. The role principals are
    # intentionally retained because they may be managed outside this migration.
    op.drop_index("ix_chunks_owner_id", table_name="chunks")
    op.drop_index("ix_documents_owner_id", table_name="documents")
    op.drop_constraint("fk_chunks_owner_file_documents", "chunks", type_="foreignkey")
    op.drop_constraint("fk_documents_parent_owner_file", "documents", type_="foreignkey")
    op.drop_constraint("uq_documents_owner_file_id", "documents", type_="unique")
    op.drop_constraint("fk_chunks_owner_id_users", "chunks", type_="foreignkey")
    op.drop_constraint("fk_documents_owner_id_users", "documents", type_="foreignkey")
    op.create_foreign_key(
        "fk_documents_parent_file_id_documents",
        "documents",
        "documents",
        ["parent_file_id"],
        ["file_id"],
        ondelete="CASCADE",
    )
    op.drop_column("chunks", "owner_id")
    op.drop_column("documents", "owner_id")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")


