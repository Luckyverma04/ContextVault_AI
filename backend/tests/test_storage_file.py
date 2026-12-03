"""Stage 1: storage interface, FileStore and the factory."""
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app import cli
from app.ingestion.models import Chunk, FileNode, FileStatus, Locator
from app.ingestion.pipeline import ingest_paths
from app.services import index_store, ollama
from app.storage.base import Store, StorageError, StorageNotAvailableError
from app.storage.factory import get_store
from app.storage.file_store import FileStore
from tests.conftest import fake_embed

BACKEND_DIR = Path(__file__).resolve().parents[1]


def node(file_id="f1", sha="a" * 64, status=FileStatus.INDEXED, **kw):
    return FileNode(file_id=file_id, root_file_id=file_id, name="a.txt", source_path="/x/a.txt",
                    source_type="txt", size_bytes=3, sha256=sha, status=status, **kw)


def chunks(file_id="f1", n=2):
    return [Chunk(file_id=file_id, root_file_id=file_id, source_type="txt", title="a.txt",
                  text=f"alpha beta {i}", locator=Locator(line_start=i + 1), ordinal=i) for i in range(n)]


def test_default_backend_is_file(settings):
    store = get_store(settings)
    assert isinstance(store, FileStore) and isinstance(store, Store)
    assert store.location == str(settings.index_path)


def test_postgres_selection_never_falls_back_to_files(settings, monkeypatch, capsys, tmp_path):
    """Whether or not the database packages are installed, an unusable PostgreSQL selection must
    fail (exit 1), leak no password, and never read or write the file backend."""
    pg = dataclasses.replace(
        settings, storage_backend="postgres", database_url="postgresql://u:SECRET@127.0.0.1:1/db",
        db_connect_timeout=2,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: pg)
    monkeypatch.setattr(ollama, "embed_texts", fake_embed)
    f = tmp_path / "a.txt"
    f.write_text("hello world")
    assert cli.main(["ingest", str(f)]) == 1
    captured = capsys.readouterr()
    assert "SECRET" not in captured.out + captured.err and captured.err.startswith("Error:")
    assert not settings.index_path.exists() and not settings.manifest_file.exists()
    assert issubclass(StorageError, RuntimeError)


def test_unknown_backend_is_rejected(settings):
    with pytest.raises(StorageNotAvailableError):
        get_store(dataclasses.replace(settings, storage_backend="mongo"))


def test_file_only_import_needs_no_database_packages():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(BACKEND_DIR)!r})\n"
        "import app.cli, app.storage.factory, app.storage.file_store, app.ingestion.pipeline\n"
        "from app.core.config import Settings\n"
        "app.storage.factory.get_store(Settings())\n"
        "bad = [m for m in ('sqlalchemy','psycopg','pgvector','alembic') if m in sys.modules]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run([sys.executable, "-I", "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True,
                            env=dict(os.environ))  # full environment: Windows Python needs SystemRoot etc.
    assert result.returncode == 0, result.stderr


def test_add_file_flush_and_reload(settings):
    store = FileStore(settings)
    store.begin_ingest()
    store.add_file(node(), chunks(), fake_embed(["alpha beta 0", "alpha beta 1"]))
    assert not settings.index_path.exists()          # nothing written before flush
    store.flush()
    assert settings.index_path.is_file() and settings.manifest_file.is_file()

    fresh = FileStore(settings)
    index = fresh.open_search()
    assert len(index) == 2 and index.records[0]["chunk_key"] == "f1:0" and index.records[1]["chunk_id"] == 1
    assert fresh.find_duplicate("a" * 64).file_id == "f1"
    assert fresh.find_duplicate("b" * 64) is None


def test_failed_files_are_recorded_but_not_duplicates(settings):
    store = FileStore(settings)
    store.begin_ingest()
    store.record_failure(node(status=FileStatus.FAILED))
    store.flush()
    assert not settings.index_path.exists()          # failures alone never create an index
    assert FileStore(settings).find_duplicate("a" * 64) is None
    assert settings.manifest_file.is_file()


def test_dimension_mismatch_raises_and_changes_nothing(settings):
    store = FileStore(settings)
    store.begin_ingest()
    store.add_file(node(), chunks(), fake_embed(["a", "b"], dim=8))
    with pytest.raises(ValueError):
        store.add_file(node("f2", "c" * 64), chunks("f2"), fake_embed(["a", "b"], dim=16))
    assert len(store.index) == 2 and store.manifest.get("f2") is None


def test_flush_is_idempotent_and_skips_clean_state(settings):
    store = FileStore(settings)
    store.begin_ingest()
    store.flush()
    assert not settings.index_path.exists() and not settings.manifest_file.exists()
    store.add_file(node(), chunks(), fake_embed(["a", "b"]))
    store.flush()
    mtime = settings.index_path.stat().st_mtime_ns
    store.flush()
    assert settings.index_path.stat().st_mtime_ns == mtime


def test_open_search_source_filter_and_missing_index(settings):
    with pytest.raises(FileNotFoundError):
        FileStore(settings).open_search()
    store = FileStore(settings)
    store.begin_ingest()
    store.add_file(node(), chunks(), fake_embed(["a", "b"]))
    store.flush()
    assert len(FileStore(settings).open_search("A.TXT")) == 2
    with pytest.raises(ValueError):
        FileStore(settings).open_search("nothing-like-this")


def test_replace_video_chunks_keeps_ingested_and_checks_before_building(settings):
    store = FileStore(settings)
    store.begin_ingest()
    store.add_file(node(), chunks(), fake_embed(["alpha beta 0", "alpha beta 1"]))
    store.flush()

    def build():
        rec = [{"chunk_id": 0, "title": "video_01", "number": "01", "start": 0.0, "end": 1.0, "text": "alpha beta 0"}]
        return index_store.Index(rec, index_store.normalise(fake_embed(["alpha beta 0"])))

    s2 = FileStore(settings)
    assert s2.replace_video_chunks(build) == (1, 2)
    final = index_store.load_index(settings.index_path)
    assert [r["title"] for r in final.records] == ["video_01", "a.txt", "a.txt"]
    assert [r["chunk_id"] for r in final.records] == [0, 1, 2]

    settings.index_path.write_bytes(b"not a joblib file")
    called = []
    with pytest.raises(Exception):
        FileStore(settings).replace_video_chunks(lambda: called.append(1))
    assert not called


class RecordingStore(FileStore):
    def __init__(self, settings):
        super().__init__(settings)
        self.calls = []

    def begin_ingest(self):
        self.calls.append("begin")
        super().begin_ingest()

    def flush(self):
        self.calls.append("flush")
        super().flush()


def test_ingest_paths_accepts_an_injected_store(settings, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello world, this is a document")
    store = RecordingStore(settings)
    report = ingest_paths([f], settings, fake_embed, store=store)
    assert report.count(FileStatus.INDEXED) == 1 and store.calls == ["begin", "flush"]
    again = ingest_paths([f], settings, fake_embed, store=RecordingStore(settings))
    assert again.count(FileStatus.DUPLICATE) == 1


def test_save_false_does_not_flush(settings, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello world, this is a document")
    ingest_paths([f], settings, fake_embed, save=False)
    assert not settings.index_path.exists()
