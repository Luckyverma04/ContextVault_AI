"""Pick the storage backend from settings. The file backend is the default; selecting PostgreSQL
never falls back to files."""
from __future__ import annotations

from app.core.config import Settings
from app.storage.base import Store, StorageNotAvailableError


def get_store(settings: Settings) -> Store:
    if settings.storage_backend == "file":
        from app.storage.file_store import FileStore

        return FileStore(settings)
    if settings.storage_backend == "postgres":
        # Imported lazily so file-only users never need SQLAlchemy / psycopg / pgvector.
        try:
            from app.storage.postgres_store import PostgresStore
        except ImportError as exc:
            raise StorageNotAvailableError(
                "STORAGE_BACKEND=postgres needs the database packages "
                "(pip install -r requirements.txt: sqlalchemy, alembic, psycopg, pgvector). "
                f"Missing: {exc.name or exc}. Nothing was read or written."
            ) from None
        return PostgresStore(settings)
    raise StorageNotAvailableError(f"Unknown STORAGE_BACKEND {settings.storage_backend!r}.")
