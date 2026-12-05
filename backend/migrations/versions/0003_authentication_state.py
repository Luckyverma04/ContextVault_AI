"""Add authentication state for token revocation and login throttling."""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0003_authentication_state"
down_revision: Union[str, None] = "0002_multi_user_foundation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("users", sa.Column("token_version", sa.Integer(), server_default=sa.text("0"), nullable=False))
    op.add_column("users", sa.Column("failed_login_count", sa.Integer(), server_default=sa.text("0"), nullable=False))
    op.add_column("users", sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint("ck_users_token_version_nonnegative", "users", "token_version >= 0")
    op.create_check_constraint("ck_users_failed_login_count_nonnegative", "users", "failed_login_count >= 0")


def downgrade() -> None:
    op.drop_constraint("ck_users_failed_login_count_nonnegative", "users", type_="check")
    op.drop_constraint("ck_users_token_version_nonnegative", "users", type_="check")
    op.drop_column("users", "locked_until")
    op.drop_column("users", "failed_login_count")
    op.drop_column("users", "token_version")
