"""PostgresStore checks that need the Python database packages but NO running database."""
import dataclasses

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("alembic")

from app.storage.base import StorageError  # noqa: E402
from app.storage.factory import get_store  # noqa: E402
from app.storage.postgres_store import PostgresStore  # noqa: E402

URL = "postgresql://someuser:s3cr3t-pw@127.0.0.1:1/nodb?sslmode=disable"


@pytest.fixture
def pg_settings(settings):
    return dataclasses.replace(settings, storage_backend="postgres", database_url=URL, db_connect_timeout=2)


def test_factory_returns_postgres_store_without_connecting(pg_settings):
    store = get_store(pg_settings)
    assert isinstance(store, PostgresStore)
    store.close()


def test_location_hides_the_password(pg_settings):
    store = PostgresStore(pg_settings)
    assert "s3cr3t-pw" not in store.location and "***" in store.location
    store.close()


def test_unreachable_database_gives_a_clear_error_without_the_password(pg_settings):
    store = PostgresStore(pg_settings)
    with pytest.raises(StorageError) as exc:
        store.begin_ingest()
    message = str(exc.value)
    assert "s3cr3t-pw" not in message and "python -m app.db init" in message
    store.close()


def test_add_file_validates_before_touching_the_database(pg_settings):
    """Bad embeddings are rejected locally, so no connection is attempted (the URL is unreachable)."""
    import numpy as np

    from app.db.vectors import EmbeddingDimensionError
    from app.ingestion.models import Chunk, FileNode, FileStatus, Locator

    node = FileNode("f", "f", "a.txt", "/a.txt", "txt", 1, "a" * 64, FileStatus.INDEXED, chunk_count=1)
    chunk = Chunk("f", "f", "txt", "a.txt", "text", Locator(), 0)
    store = PostgresStore(pg_settings)
    with pytest.raises(EmbeddingDimensionError):
        store.add_file(node, [chunk], np.ones((1, 256), dtype=np.float32))
    with pytest.raises(EmbeddingDimensionError):
        store.add_file(node, [chunk], np.zeros((1, 1024), dtype=np.float32))
    with pytest.raises(ValueError):
        store.add_file(node, [chunk], np.ones((2, 1024), dtype=np.float32))
    failed = dataclasses.replace(node, status=FileStatus.FAILED)
    with pytest.raises(ValueError):
        store.add_file(failed, [chunk], np.ones((1, 1024), dtype=np.float32))
    store.close()
