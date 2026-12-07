"""Persist the AI engine selected for each upload job."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0007_upload_engine_mode"
down_revision: Union[str, None] = "0006_semantic_cache"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("upload_jobs", sa.Column("engine_mode", sa.String(length=16), nullable=True))


def downgrade() -> None:
    op.drop_column("upload_jobs", "engine_mode")
