"""Persistent record of every file that was ingested (or failed), as a JSON file.

Identity is `file_id` (random, never derived from the filename). Content identity is the
SHA-256, used only to detect duplicates. The file is written atomically (temp file +
`os.replace`) so a crash cannot leave a half-written manifest; `os.replace` is retried briefly
because Windows can raise PermissionError while an antivirus/indexer has the file open.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterator, Optional

from app.core.fsutil import replace_with_retry
from app.ingestion.models import FileNode, FileStatus

MANIFEST_VERSION = 1


class ManifestError(RuntimeError):
    pass


class Manifest:
    def __init__(self, path: Path, nodes: Optional[dict[str, FileNode]] = None):
        self.path = path
        self._nodes: dict[str, FileNode] = nodes or {}
        self.dirty = False  # True once something changed that save() has not written yet

    # ---- persistence -------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> "Manifest":
        if not path.is_file():
            return cls(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            version = int(data.get("version", 1))
            if version > MANIFEST_VERSION:
                raise ManifestError(
                    f"{path} was written by a newer version (v{version}); please update ContextVault."
                )
            nodes = {n["file_id"]: FileNode.from_dict(n) for n in data.get("files", [])}
        except ManifestError:
            raise
        except (ValueError, KeyError, TypeError) as exc:
            raise ManifestError(
                f"Manifest {path} is unreadable ({exc}). It was NOT modified; fix or move it aside."
            ) from exc
        return cls(path, nodes)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": MANIFEST_VERSION, "files": [n.to_dict() for n in self._nodes.values()]}
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            replace_with_retry(tmp_name, str(self.path))
            self.dirty = False
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    # ---- queries -----------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._nodes)

    def __iter__(self) -> Iterator[FileNode]:
        return iter(self._nodes.values())

    def get(self, file_id: str) -> Optional[FileNode]:
        return self._nodes.get(file_id)

    def roots(self) -> list[FileNode]:
        return [n for n in self._nodes.values() if n.parent_file_id is None]

    def find_indexed_by_sha256(self, sha256: str) -> Optional[FileNode]:
        for node in self._nodes.values():
            if node.sha256 == sha256 and node.status == FileStatus.INDEXED:
                return node
        return None

    # ---- mutation ----------------------------------------------------------------------
    def add(self, node: FileNode) -> None:
        """Insert a node. A new *failed/skipped* attempt for the same path and content replaces the
        previous one instead of piling up; indexed nodes are never replaced."""
        retryable = (FileStatus.FAILED, FileStatus.SKIPPED)
        if node.status in retryable:
            stale = [
                fid for fid, n in self._nodes.items()
                if n.status in retryable and n.sha256 == node.sha256 and n.source_path == node.source_path
            ]
            for fid in stale:
                del self._nodes[fid]
        self._nodes[node.file_id] = node
        self.dirty = True
