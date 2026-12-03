"""File backend: `index.joblib` + JSON manifest. Wraps the existing `index_store` and `Manifest`
unchanged, so file formats and behaviour are exactly what they were before the abstraction."""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from app.core.config import Settings
from app.ingestion.manifest import Manifest
from app.ingestion.models import Chunk, FileNode
from app.services import index_store
from app.services.index_store import Index
from app.storage.base import Store


class FileStore(Store):
    backend_name = "file"

    def __init__(self, settings: Settings):
        self.settings = settings
        self._manifest: Optional[Manifest] = None
        self._index: Optional[Index] = None
        self._index_dirty = False

    @property
    def location(self) -> str:
        return str(self.settings.index_path)

    # State is loaded lazily so `ask` never reads the manifest (a bad manifest must not break it).
    @property
    def manifest(self) -> Manifest:
        if self._manifest is None:
            self._manifest = Manifest.load(self.settings.manifest_file)
        return self._manifest

    @property
    def index(self) -> Index:
        if self._index is None:
            path = self.settings.index_path
            self._index = index_store.load_index(path) if path.is_file() else index_store.empty_index()
        return self._index

    # ---- ingestion ---------------------------------------------------------------------
    def begin_ingest(self) -> None:
        self.manifest  # noqa: B018  (manifest first, then index: same order as before)
        self.index  # noqa: B018

    def find_duplicate(self, sha256: str) -> Optional[FileNode]:
        return self.manifest.find_indexed_by_sha256(sha256)

    def add_file(self, node: FileNode, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        new_index = index_store.append_records(self.index, [c.to_record(0) for c in chunks], vectors)
        self._index = new_index
        self._index_dirty = self._index_dirty or bool(chunks)
        self.manifest.add(node)

    def record_failure(self, node: FileNode) -> None:
        self.manifest.add(node)

    def flush(self) -> None:
        # Index first, then manifest; both are written even after an interrupted batch.
        if self._index_dirty and self._index is not None:
            index_store.save_index(self._index, self.settings.index_path)
            self._index_dirty = False
        if self._manifest is not None and self._manifest.dirty:
            self._manifest.save()

    # ---- search ------------------------------------------------------------------------
    def open_search(self, source: Optional[str] = None) -> Any:
        index = index_store.load_index(self.settings.index_path)
        if source:
            index = index_store.filter_index(index, source)
        return index

    # ---- legacy video embedding ----------------------------------------------------------
    def replace_video_chunks(self, build: Callable[[], Index]) -> tuple[int, int]:
        path = self.settings.index_path
        kept = index_store.ingested_part(index_store.load_index(path)) if path.is_file() else index_store.empty_index()
        index = build()
        video_chunks = len(index)
        if len(kept):
            index = index_store.append_records(index, kept.records, kept.embeddings)
        index_store.save_index(index, path)
        self._index, self._index_dirty = None, False  # cached state is stale now
        return video_chunks, len(kept)
