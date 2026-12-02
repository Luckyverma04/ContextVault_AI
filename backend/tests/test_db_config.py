"""Settings for the storage backend and database pool (no database needed)."""
from pathlib import Path

import pytest

from app.core.config import STORAGE_BACKENDS, Settings, get_settings

DB_ENV = [
    "STORAGE_BACKEND", "DATABASE_URL", "DB_POOL_SIZE", "DB_MAX_OVERFLOW", "DB_POOL_TIMEOUT",
    "DB_POOL_RECYCLE", "DB_POOL_PRE_PING", "DB_CONNECT_TIMEOUT", "DB_ECHO",
]


@pytest.fixture(autouse=True)
def clean_db_env(monkeypatch):
    for name in DB_ENV:
        monkeypatch.delenv(name, raising=False)


def test_file_backend_is_the_default():
    settings = get_settings()
    assert settings.storage_backend == "file" and not settings.use_postgres
    assert settings.database_url is None
    assert STORAGE_BACKENDS == ("file", "postgres")


def test_settings_still_constructible_the_old_way(tmp_path):
    # tests/conftest.py builds Settings with only the pre-Phase-3 fields.
    s = Settings(index_path=tmp_path / "index.joblib")
    assert s.storage_backend == "file" and s.database_url is None


def test_pool_defaults():
    s = get_settings()
    assert (s.db_pool_size, s.db_max_overflow, s.db_pool_timeout, s.db_pool_recycle) == (5, 10, 30.0, 1800)
    assert s.db_pool_pre_ping is True and s.db_echo is False and s.db_connect_timeout == 10


def test_reads_postgres_settings_from_env(monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", " Postgres ")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@host/db")
    monkeypatch.setenv("DB_POOL_SIZE", "2")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "3")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "7.5")
    monkeypatch.setenv("DB_POOL_RECYCLE", "60")
    monkeypatch.setenv("DB_POOL_PRE_PING", "false")
    monkeypatch.setenv("DB_ECHO", "yes")
    s = get_settings()
    assert s.use_postgres and s.database_url == "postgresql://u:p@host/db"
    assert (s.db_pool_size, s.db_max_overflow, s.db_pool_timeout, s.db_pool_recycle) == (2, 3, 7.5, 60)
    assert s.db_pool_pre_ping is False and s.db_echo is True


def test_invalid_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "mongo")
    with pytest.raises(ValueError, match="STORAGE_BACKEND"):
        get_settings()


def test_postgres_backend_requires_database_url(monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    with pytest.raises(ValueError, match="DATABASE_URL"):
        get_settings()


def test_database_url_alone_does_not_switch_backend(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@host/db")
    assert get_settings().storage_backend == "file"


def test_bad_boolean_is_rejected(monkeypatch):
    monkeypatch.setenv("DB_ECHO", "maybe")
    with pytest.raises(ValueError, match="DB_ECHO"):
        get_settings()


def test_database_url_is_not_leaked_by_repr(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:s3cretpw@host/db")
    s = get_settings()
    assert "s3cretpw" not in repr(s) and "s3cretpw" not in str(s)


def test_env_example_has_database_settings_and_no_secrets():
    text = (Path(__file__).resolve().parents[2] / ".env.example").read_text(encoding="utf-8")
    for name in ("STORAGE_BACKEND=file", "DATABASE_URL", "DB_POOL_SIZE", "DB_MAX_OVERFLOW", "DB_POOL_TIMEOUT"):
        assert name in text
    live = [l for l in text.splitlines() if l.startswith("DATABASE_URL=")]
    assert all("@" not in l for l in live), "a real connection string must not be committed"
