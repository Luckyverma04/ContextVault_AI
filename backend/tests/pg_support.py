
"""Shared helpers for tests that need a real PostgreSQL + pgvector database.

Every test connection works inside a throw-away schema (`cv_test_<random>`) that is dropped afterwards.
Use a DEDICATED test database or Neon branch, never production.

Configuration (environment variables, never printed):
  TEST_DATABASE_URL   PostgreSQL URL of the test branch. Use Neon's DIRECT (non-"-pooler") host.
  REQUIRE_PG_TESTS=1  Turn "no TEST_DATABASE_URL" from a silent skip into an error. Use it whenever
                      you intend to actually run the integration tests.

Why the direct host: schema isolation needs a per-connection `search_path`, and the migrations need
real sessions. Neon's pooled endpoint is PgBouncer in transaction mode: it rejects `search_path` as
a startup option, and a session-level `SET` is not guaranteed to follow your queries across transactions.
These helpers therefore refuse a "-pooler" host instead of running on something they cannot isolate.
"""
import os
import re
import uuid
from contextlib import contextmanager

import pytest

from tests.conftest import fake_embed

SCHEMA_PREFIX = "cv_test_"
_TABLES = ("users", "documents", "chunks", "chunk_embeddings", "alembic_version")

# Neon is a remote server: idle TCP connections get dropped ("server closed the connection
# unexpectedly"). Keepalives + a short pool_recycle keep pooled connections healthy.
_CONNECT_ARGS = {
    "prepare_threshold": None,
    "connect_timeout": 30,
    "keepalives": 1,
    "keepalives_idle": 20,
    "keepalives_interval": 10,
    "keepalives_count": 5,
}

TEST_URL = os.getenv("TEST_DATABASE_URL", "").strip()
REQUIRE_PG = os.getenv("REQUIRE_PG_TESTS", "").strip() == "1"
RUN_PG = bool(TEST_URL) or REQUIRE_PG


# Without a URL the tests are skipped (CI has no database), unless REQUIRE_PG_TESTS=1: then they run
# and the engine fixture fails with an explicit message, so a missing URL can never look like success.
requires_pg = pytest.mark.skipif(
    not RUN_PG,
    reason="TEST_DATABASE_URL is not set (set it to a Neon TEST branch; REQUIRE_PG_TESTS=1 makes this an error)",
)


def embed_1024(texts, settings=None):
    """Deterministic fake embedder with the 1024 dimensions PostgreSQL storage requires."""
    return fake_embed(texts, settings, dim=1024)


def _endpoint_key(url) -> tuple:
    """(host without '-pooler', database): identifies a Neon branch endpoint, no credentials."""
    return ((url.host or "").replace("-pooler", ""), url.database or "")


def _checked_url() -> str:
    """The normalised test URL, after the safety checks. Calls pytest.fail with a credential-free message."""
    from sqlalchemy.engine import make_url

    from app.db.session import normalize_database_url

    if not TEST_URL:
        pytest.fail(
            "REQUIRE_PG_TESTS=1 but TEST_DATABASE_URL is not set. "
            "Set it to a Neon TEST branch (direct host) in this PowerShell session.",
            pytrace=False,
        )

    try:
        url = normalize_database_url(TEST_URL)
    except ValueError as exc:
        # Message never contains the URL.
        pytest.fail(f"TEST_DATABASE_URL is invalid: {exc}", pytrace=False)

    parsed = make_url(url)

    if "-pooler" in (parsed.host or ""):
        pytest.fail(
            "TEST_DATABASE_URL points at Neon's pooled endpoint ('-pooler'). "
            "Schema-isolated integration tests need the DIRECT connection string: "
            "copy it from Neon > Connect with 'Connection pooling' switched off, for the TEST branch.",
            pytrace=False,
        )

    for var in ("DATABASE_URL",):
        other = os.getenv(var, "").strip()
        if other:
            try:
                same = (
                    _endpoint_key(make_url(normalize_database_url(other)))
                    == _endpoint_key(parsed)
                )
            except ValueError:
                same = False

            if same:
                pytest.fail(
                    f"TEST_DATABASE_URL points at the same database as {var}. "
                    "Create a separate Neon branch for tests; refusing to run.",
                    pytrace=False,
                )

    return url


def _snapshot_other_schemas(conn, schema: str) -> set:
    from sqlalchemy import text

    names = ", ".join(f"'{t}'" for t in _TABLES)
    rows = conn.execute(
        text(
            f"SELECT schemaname, tablename "
            f"FROM pg_tables "
            f"WHERE tablename IN ({names}) AND schemaname <> :s"
        ),
        {"s": schema},
    )
    return {(r[0], r[1]) for r in rows}


def _make_engine(url: str, schema: str):
    """Engine that keeps application tables inside the temporary test schema.

    schema_translate_map ensures ORM-generated SQL targets the test schema explicitly.
    The search_path still includes public so PostgreSQL can resolve the pgvector extension type.
    """
    from sqlalchemy import create_engine, event

    assert re.fullmatch(
        SCHEMA_PREFIX + r"[0-9a-f]{10}", schema
    ), "unsafe schema name"

    base_engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=120,
        connect_args=dict(_CONNECT_ARGS),
    )

    @event.listens_for(base_engine, "connect")
    def _set_search_path(dbapi_connection, _record):
        with dbapi_connection.cursor() as cur:
            cur.execute(f'SET search_path TO "{schema}", public')

        # End the implicit transaction; the session-level SET survives the commit.
        dbapi_connection.commit()

    # Explicitly route SQLAlchemy Table objects with no declared schema
    # to the temporary test schema, preventing fallback to public tables.
    engine = base_engine.execution_options(
        schema_translate_map={None: schema}
    )

    return engine


def _assert_isolated(engine, schema: str) -> None:
    """Two simultaneous (hence distinct) connections must both resolve to the test schema."""
    from sqlalchemy import text

    with engine.connect() as c1, engine.connect() as c2:
        for conn in (c1, c2):
            assert (
                conn.execute(text("SELECT current_schema()")).scalar_one()
                == schema
            )

            search_path = (
                conn.execute(text("SHOW search_path"))
                .scalar_one()
                .replace('"', "")
                .split(",")[0]
                .strip()
            )
            assert search_path == schema


@contextmanager
def schema_engine(migrate: bool = True):
    """An Engine whose search_path is a fresh schema (migrated unless `migrate=False`)."""
    from sqlalchemy import create_engine, text

    from app.db.init_db import init_database

    url = _checked_url()
    schema = SCHEMA_PREFIX + uuid.uuid4().hex[:10]

    admin = create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=120,
        connect_args=dict(_CONNECT_ARGS),
    )

    with admin.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))

    engine = _make_engine(url, schema)

    try:
        _assert_isolated(engine, schema)

        with admin.connect() as conn:
            before = _snapshot_other_schemas(conn, schema)

        if migrate:
            init_database(engine)

            with engine.connect() as conn:
                found = {
                    r[0]
                    for r in conn.execute(
                        text(
                            "SELECT tablename FROM pg_tables "
                            "WHERE schemaname = :s"
                        ),
                        {"s": schema},
                    )
                }

            assert set(_TABLES) <= found, (
                "migrations did not create the tables in the test schema"
            )

        # Proof that migrations did not leak into public (or any other) schema.
        with admin.connect() as conn:
            assert _snapshot_other_schemas(conn, schema) == before, (
                "migration touched a schema other than the test schema"
            )

        yield engine

    finally:
        engine.dispose()

        with admin.begin() as conn:
            conn.execute(
                text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            )

        admin.dispose()

