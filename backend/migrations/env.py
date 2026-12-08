"""Alembic environment. The URL is never read from alembic.ini.

Resolution order for the database:
  1. an Engine passed as `config.attributes["engine"]` (used by app.db.init_db and the tests)
  2. DATABASE_URL via `Settings` (the normal `alembic ...` command line)
Offline mode (`alembic upgrade head --sql`) needs no database at all.
"""
from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from pgvector.sqlalchemy import Vector
from sqlalchemy import Engine, pool

from app.core.config import get_settings
from app.db import models  # noqa: F401  (registers the tables on Base.metadata)
from app.db.base import Base
from app.db.session import create_db_engine

config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def include_object(obj, name, type_, reflected, compare_to):
    """Autogenerate/`alembic check` must never propose dropping Alembic's own version table."""
    return not (type_ == "table" and name == "alembic_version")


def _engine() -> Engine:
    engine = config.attributes.get("engine")
    if engine is not None:
        return engine
    settings = get_settings()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL is not set. Copy .env.example to .env and set it (see docs/DATABASE_SETUP.md).")
    return create_db_engine(settings)


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting."""
    context.configure(
        url="postgresql+psycopg://",
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        version_num_length=128,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = _engine()
    owns_engine = config.attributes.get("engine") is None
    try:
        with engine.connect() as connection:
            # Let reflection recognise the pgvector column type (otherwise it warns and sees NullType).
            connection.dialect.ischema_names["vector"] = Vector
            # Keep alembic_version in the same schema the tables are created in (the first entry of
            # search_path, normally "public"); otherwise a same-named table elsewhere on the
            # search_path could make Alembic think the schema is already migrated.
            version_schema = connection.exec_driver_sql("SELECT current_schema()").scalar()
            # The SELECT above autobegins a transaction. End it, or Alembic would not own the
            # transaction it migrates in and the DDL would be rolled back when the connection closes.
            connection.commit()
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
                include_object=include_object,
                version_table_schema=version_schema,
                version_num_length=128,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        if owns_engine:
            engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
