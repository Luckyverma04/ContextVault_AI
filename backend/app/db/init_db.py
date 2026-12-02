"""Database initialisation: the pgvector extension and Alembic migrations.

Alembic lives in `backend/alembic.ini` + `backend/migrations/`. These helpers drive it from
Python so the app, tests and `python -m app.db` all use the same path, from any working directory.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from app.db.health import HealthReport, check_database, scrub

log = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[2]
ALEMBIC_INI = BACKEND_DIR / "alembic.ini"
MIGRATIONS_DIR = BACKEND_DIR / "migrations"


class DatabaseInitError(RuntimeError):
    pass


def alembic_config(engine: Optional[Engine] = None) -> Config:
    """Alembic config. With `engine`, migrations run on it; otherwise env.py builds one from settings."""
    cfg = Config(str(ALEMBIC_INI))
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.attributes["configure_logger"] = False  # keep the application's logging setup
    if engine is not None:
        cfg.attributes["engine"] = engine
    return cfg


def head_revision() -> str:
    """The newest migration revision shipped with the code (no database needed)."""
    head = ScriptDirectory.from_config(alembic_config()).get_current_head()
    assert head is not None
    return head


def ensure_pgvector_extension(engine: Engine) -> None:
    """`CREATE EXTENSION IF NOT EXISTS vector`. Needs a role allowed to create extensions."""
    url = engine.url.render_as_string(hide_password=False)
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    except DBAPIError as exc:
        raise DatabaseInitError(
            "Could not enable the pgvector extension: "
            + scrub(str(exc.orig or exc).strip().splitlines()[0], url)
            + ". On Neon run `CREATE EXTENSION vector;` in the SQL editor, or use a role with permission."
        ) from exc


def run_migrations(engine: Optional[Engine] = None, revision: str = "head") -> None:
    """Upgrade the schema to `revision` (default: latest)."""
    command.upgrade(alembic_config(engine), revision)


def downgrade_migrations(engine: Optional[Engine] = None, revision: str = "base") -> None:
    command.downgrade(alembic_config(engine), revision)


def init_database(engine: Optional[Engine] = None) -> HealthReport:
    """Enable pgvector, apply all migrations, and return a fresh health report. Idempotent.

    Does not import any index.joblib data; that is a separate, explicit step.
    """
    if engine is None:
        from app.db.session import get_engine

        engine = get_engine()
    ensure_pgvector_extension(engine)
    run_migrations(engine)
    return check_database(engine)
