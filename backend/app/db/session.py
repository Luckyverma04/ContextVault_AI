"""Engine and session management for PostgreSQL.

Nothing connects at import time or when an engine is created; the first connection is made on
first use. The URL comes from `DATABASE_URL` (via `Settings`) and is never logged unredacted.
"""
from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import Settings, get_settings

log = logging.getLogger(__name__)

_POSTGRES_DRIVERS = {"postgres", "postgresql"}


class DatabaseNotConfiguredError(RuntimeError):
    """DATABASE_URL is not set."""


def normalize_database_url(url: str) -> str:
    """Return a SQLAlchemy URL that uses the psycopg 3 driver.

    Neon and most hosts hand out `postgresql://...` (or `postgres://...`); SQLAlchemy would pick
    psycopg2 for those, which is not installed. Explicit drivers (`postgresql+psycopg://`) are kept.
    Raises ValueError for anything that is not PostgreSQL, without echoing the URL.
    """
    try:
        parsed = make_url(url.strip())
    except ArgumentError as exc:
        raise ValueError("DATABASE_URL is not a valid database URL.") from exc
    backend = parsed.get_backend_name()
    if backend not in _POSTGRES_DRIVERS:
        raise ValueError("DATABASE_URL must be a PostgreSQL URL (postgresql://...).")
    if parsed.drivername in _POSTGRES_DRIVERS:
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed.render_as_string(hide_password=False)


def redact_database_url(url: str) -> str:
    """The URL with the password replaced by `***`; safe to print or log."""
    try:
        return make_url(url.strip()).render_as_string(hide_password=True)
    except ArgumentError:
        return "<invalid database url>"


def create_db_engine(settings: Optional[Settings] = None) -> Engine:
    """Build an Engine from settings. Does not open a connection."""
    settings = settings or get_settings()
    if not settings.database_url:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL is not set. Copy .env.example to .env and set it (see docs/DATABASE_SETUP.md)."
        )
    url = normalize_database_url(settings.database_url)
    kwargs: dict = {
        "echo": settings.db_echo,
        "pool_pre_ping": settings.db_pool_pre_ping,
        # prepare_threshold=None disables server-side prepared statements, which break behind
        # PgBouncer in transaction mode (e.g. Neon's pooled "-pooler" endpoint).
        "connect_args": {
            "connect_timeout": settings.db_connect_timeout,
            "prepare_threshold": None,
            # TCP keepalives stop remote servers (Neon) from silently dropping idle connections.
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 5,
        },
    }
    if settings.db_pool_size <= 0:
        kwargs["poolclass"] = NullPool
    else:
        kwargs.update(
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout,
            pool_recycle=settings.db_pool_recycle,
        )
    log.debug("Creating engine for %s", redact_database_url(url))
    return create_engine(url, **kwargs)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


_lock = threading.Lock()
_engine: Optional[Engine] = None
_factory: Optional[sessionmaker[Session]] = None


def get_engine() -> Engine:
    """Process-wide engine, created on first use from the current settings."""
    global _engine, _factory
    with _lock:
        if _engine is None:
            _engine = create_db_engine()
            _factory = create_session_factory(_engine)
        return _engine


def get_session_factory() -> sessionmaker[Session]:
    get_engine()
    assert _factory is not None
    return _factory


@contextmanager
def session_scope(factory: Optional[sessionmaker[Session]] = None) -> Iterator[Session]:
    """Commit on success, roll back on error, always close."""
    session = (factory or get_session_factory())()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine() -> None:
    """Dispose the shared engine (tests, or after changing settings)."""
    global _engine, _factory
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _factory = None
