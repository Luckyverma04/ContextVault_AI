"""Storage interface: where chunks, embeddings and per-file records live.

Two backends implement it: `FileStore` (index.joblib + JSON manifest, the default) and, in later
stages, a PostgreSQL + pgvector store. The ingestion pipeline, `embed` and `ask` talk only to this
interface. Nothing here imports SQLAlchemy.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Sequence

import numpy as np

from app.ingestion.models import Chunk, FileNode
from app.services.index_store import Index


class StorageError(RuntimeError):
    """A storage problem that can be explained to the user (caught by the CLI)."""


class StorageNotAvailableError(StorageError):
    """The selected backend cannot be used (never silently replaced by another backend)."""


class Store(ABC):
    backend_name: str = ""

    # ---- description -------------------------------------------------------------------
    @property
    @abstractmethod
    def location(self) -> str:
        """Short, credential-free description of where data is stored (for CLI messages)."""

    # ---- ingestion ---------------------------------------------------------------------
    @abstractmethod
    def begin_ingest(self) -> None:
        """Load whatever state ingestion needs. Raises if existing data is unreadable."""

    @abstractmethod
    def find_duplicate(self, sha256: str) -> Optional[FileNode]:
        """An already *indexed* file with identical content, if any."""

    @abstractmethod
    def add_file(self, node: FileNode, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Store an indexed file: its record, chunks and embeddings. Raises on invalid input
        (e.g. embedding size mismatch) without storing anything for this file."""

    @abstractmethod
    def record_failure(self, node: FileNode) -> None:
        """Record a failed or skipped file."""

    @abstractmethod
    def flush(self) -> None:
        """Persist anything still buffered. Safe to call more than once."""

    # ---- search ------------------------------------------------------------------------
    @abstractmethod
    def open_search(self, source: Optional[str] = None) -> Any:
        """Object accepted by `answer_question` as its `index`. `source` restricts the search to
        files whose name contains it (case-insensitive) or whose file_id starts with it."""

    # ---- legacy video embedding ----------------------------------------------------------
    @abstractmethod
    def replace_video_chunks(self, build: Callable[[], Index]) -> tuple[int, int]:
        """Replace the legacy video chunks with `build()`'s result, keeping chunks of ingested
        files. Existing data is checked *before* `build()` runs (it is slow), so a storage
        problem surfaces first. Returns (video_chunks, kept_document_chunks)."""

    # ---- legacy index import -------------------------------------------------------------
    def import_legacy_index(self, data: Any, dry_run: bool = False) -> Any:
        """Import a legacy `index.joblib` + manifest (`app.storage.legacy_import.LegacyData`).
        Only the PostgreSQL backend supports it: the file backend already *is* that format."""
        raise StorageNotAvailableError(
            f"import-index imports into PostgreSQL, but the '{self.backend_name}' backend is selected. "
            "Set STORAGE_BACKEND=postgres (and DATABASE_URL) to import."
        )

    # ---- lifecycle ---------------------------------------------------------------------
    def close(self) -> None:  # pragma: no cover - default is a no-op
        return None

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
