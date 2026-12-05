"""Engine factory, URL handling, health checks and migration scripts (no database needed)."""
import io
import json
import logging
from contextlib import redirect_stdout

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("alembic")
pytest.importorskip("psycopg")

from alembic.script import ScriptDirectory
from sqlalchemy.pool import NullPool, QueuePool

from app.core.config import Settings
from app.db import __main__ as db_cli
from app.db.health import HealthReport, check_database, scrub
from app.db.init_db import alembic_config, head_revision
from app.db.session import (
    DatabaseNotConfiguredError,
    create_db_engine,
    normalize_database_url,
    redact_database_url,
    reset_engine,
)

SECRET = "s3cret/pw"
URL = "postgresql://user:s3cret%2Fpw@db.example.neon.tech/neondb?sslmode=require"


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    for name in ("STORAGE_BACKEND", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    yield
    reset_engine()


def settings(**kw):
    return Settings(database_url=kw.pop("database_url", URL), **kw)


# ---- URL handling ------------------------------------------------------------------------
@pytest.mark.parametrize("raw", ["postgresql://u:p@h/d", "postgres://u:p@h/d", "postgresql+psycopg://u:p@h/d"])
def test_normalize_selects_psycopg3(raw):
    assert normalize_database_url(raw).startswith("postgresql+psycopg://")


def test_normalize_keeps_query_and_password():
    out = normalize_database_url(URL)
    assert "sslmode=require" in out and "s3cret%2Fpw" in out


@pytest.mark.parametrize("raw", ["sqlite:///x.db", "mysql://u:p@h/d", "not a url", ""])
def test_normalize_rejects_non_postgres(raw):
    with pytest.raises(ValueError) as exc:
        normalize_database_url(raw)
    assert "x.db" not in str(exc.value)


def test_redact_hides_password():
    assert SECRET not in redact_database_url(URL) and "***" in redact_database_url(URL)
    assert redact_database_url("%%%") == "<invalid database url>"


def test_scrub_removes_raw_and_encoded_password():
    msg = f"failed for {SECRET} / s3cret%2Fpw"
    assert "s3cret" not in scrub(msg, URL)


# ---- engine factory (never connects) -----------------------------------------------------
def test_engine_uses_pool_settings_and_driver():
    engine = create_db_engine(settings(db_pool_size=3, db_max_overflow=4, db_pool_timeout=9.0,
                                       db_pool_recycle=120, db_pool_pre_ping=True))
    assert engine.dialect.driver == "psycopg"
    pool = engine.pool
    assert isinstance(pool, QueuePool)
    assert (pool.size(), pool._max_overflow, pool._timeout, pool._recycle) == (3, 4, 9.0, 120)
    assert pool._pre_ping is True


def test_pool_size_zero_means_no_pooling():
    assert isinstance(create_db_engine(settings(db_pool_size=0)).pool, NullPool)


def test_engine_requires_url():
    with pytest.raises(DatabaseNotConfiguredError):
        create_db_engine(Settings())


def test_engine_repr_does_not_show_password():
    assert SECRET not in repr(create_db_engine(settings())) and "s3cret" not in repr(create_db_engine(settings()))


# ---- health ------------------------------------------------------------------------------
def test_health_report_ok_logic():
    good = HealthReport(connected=True, pgvector_version="0.6.0", current_revision="a", head_revision="a")
    assert good.ok
    assert not HealthReport(connected=True, pgvector_version=None, current_revision="a", head_revision="a").ok
    assert not HealthReport(connected=True, pgvector_version="0.6.0", current_revision=None, head_revision="a").ok
    assert not HealthReport(connected=True, pgvector_version="0.6.0", current_revision="a", head_revision="a",
                            missing_tables=["chunks"]).ok


def test_health_check_on_unreachable_database_reports_and_hides_password():
    # Port 1 on localhost refuses connections immediately; nothing real is contacted.
    engine = create_db_engine(settings(database_url=f"postgresql://user:{'hunter2xyz'}@127.0.0.1:1/db",
                                       db_connect_timeout=2))
    report = check_database(engine)
    assert report.connected is False and not report.ok and report.errors
    assert "hunter2xyz" not in json.dumps(report.to_dict())


def test_health_check_without_url_reports_instead_of_raising(monkeypatch):
    monkeypatch.setattr("app.db.session.get_settings", lambda: Settings())
    report = check_database()
    assert not report.ok and "DATABASE_URL" in report.errors[0]


def test_cli_without_database_url_exits_2(monkeypatch, capsys):
    monkeypatch.setattr(db_cli, "get_settings", lambda: Settings())
    assert db_cli.main(["check"]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().err


# ---- migrations (offline: no database) ---------------------------------------------------
def test_single_linear_migration_head():
    script = ScriptDirectory.from_config(alembic_config())
    assert len(script.get_heads()) == 1 and head_revision() == "0002_multi_user_foundation"


def test_offline_migration_sql_contains_extension_vector_and_indexes():
    from alembic import command

    cfg = alembic_config()
    buffer = io.StringIO()
    cfg.output_buffer = buffer
    command.upgrade(cfg, "head", sql=True)
    sql = buffer.getvalue()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "VECTOR(1024)" in sql.upper()
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "USING gin (text_search)" in sql
    assert "CREATE TABLE users" in sql
    assert "CREATE TABLE documents" in sql and "CREATE TABLE chunks" in sql and "CREATE TABLE chunk_embeddings" in sql


def test_programmatic_migration_does_not_clobber_logging():
    cfg = alembic_config()
    assert cfg.attributes["configure_logger"] is False
    before = logging.getLogger().handlers[:]
    from alembic import command

    cfg.output_buffer = io.StringIO()
    command.upgrade(cfg, "head", sql=True)
    assert logging.getLogger().handlers == before

