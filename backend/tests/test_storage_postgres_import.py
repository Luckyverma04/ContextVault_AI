"""Stage 4: importing a legacy index.joblib + manifest into PostgreSQL.

WRITTEN BUT NOT EXECUTED where this was authored (no PostgreSQL available). See
tests/test_storage_postgres_search.py for how to run these against a dedicated test database.
"""
import dataclasses
import hashlib

import joblib
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("alembic")

from sqlalchemy import func, select, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app import cli  # noqa: E402
from app.db import models as m  # noqa: E402
from app.ingestion.manifest import Manifest  # noqa: E402
from app.ingestion.models import Chunk, FileNode, FileStatus, Locator  # noqa: E402
from app.services import index_store  # noqa: E402
from app.services.index_store import INDEX_VERSION, Index  # noqa: E402
from app.services.retrieval import search  # noqa: E402
from app.storage.base import StorageError  # noqa: E402
from app.storage.legacy_import import load_legacy  # noqa: E402
from app.storage.postgres_store import PostgresStore  # noqa: E402
from tests.pg_support import embed_1024, requires_pg, schema_engine  # noqa: E402

pytestmark = requires_pg


@pytest.fixture(scope="module")
def engine():
    with schema_engine() as eng:
        yield eng


@pytest.fixture
def pg_settings(settings):
    return dataclasses.replace(settings, storage_backend="postgres", database_url="postgresql://unused:unused@localhost/x")


@pytest.fixture
def store(engine, pg_settings):
    s = PostgresStore(pg_settings, engine=engine)
    yield s
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE documents CASCADE"))
        conn.execute(text("TRUNCATE chunks CASCADE"))


def video(n=2):
    return [{"chunk_id": i, "title": f"video_{i + 1:02d}", "number": f"{i + 1:02d}", "start": float(i * 10),
             "end": float(i * 10 + 5), "text": f"clip {i} talks about invoices and toner"} for i in range(n)]


def doc_records(fid="d" * 32, n=2):
    return [{"chunk_id": i, "title": "notes.txt", "number": "notes.txt", "start": 0.0, "end": 0.0,
             "text": f"meeting notes budget item {i}", "chunk_key": f"{fid}:{i}", "file_id": fid,
             "root_file_id": fid, "source_type": "txt", "locator": {"line_start": i + 1, "line_end": i + 1}}
            for i in range(n)]


def doc_node(fid="d" * 32, sha="a" * 64, n=2):
    return FileNode(fid, fid, "notes.txt", "/x/notes.txt", "txt", 9, sha, FileStatus.INDEXED, chunk_count=n,
                    warnings=["w1"])


def legacy(tmp_path, records, nodes=(), name="index"):
    index = tmp_path / f"{name}.joblib"
    joblib.dump({"version": INDEX_VERSION, "records": records,
                 "embeddings": index_store.normalise(embed_1024([r["text"] for r in records]))}, index)
    manifest = tmp_path / f"{name}.manifest.json"
    mf = Manifest(manifest)
    for n in nodes:
        mf.add(n)
    mf.save()
    return index, manifest


def counts(engine):
    with Session(engine) as s:
        return tuple(s.execute(select(func.count()).select_from(t)).scalar_one()
                     for t in (m.Document, m.Chunk, m.ChunkEmbedding))


def digest(*paths):
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]


def test_import_writes_documents_chunks_embeddings_and_preserves_fields(store, engine, tmp_path):
    index, manifest = legacy(tmp_path, video(2) + doc_records(), [doc_node()])
    report = store.import_legacy_index(load_legacy(index, manifest))
    assert (report.documents_new, report.chunks_new, report.video_chunks_new) == (1, 4, 2)
    assert counts(engine) == (1, 4, 4)
    with Session(engine) as s:
        doc = s.get(m.Document, "d" * 32)
        assert (doc.name, doc.source_type, doc.sha256, doc.status, doc.chunk_count) == ("notes.txt", "txt", "a" * 64, "indexed", 2)
        assert doc.warnings == ["w1"] and doc.source_path == "/x/notes.txt"
        rows = {c.title + str(c.chunk_id): c for c in s.execute(select(m.Chunk)).scalars()}
        v = rows["video_010"]
        assert (v.file_id, v.number, v.start, v.end, v.chunk_id) == (None, "01", 0.0, 5.0, 0) and v.chunk_key.startswith("legacy:")
        n = rows["notes.txt1"]
        assert n.file_id == "d" * 32 and n.chunk_key == "d" * 32 + ":1" and n.locator == {"line_start": 2, "line_end": 2}
        assert n.embedding.model == "bge-m3"


def test_importing_twice_is_idempotent(store, engine, tmp_path):
    index, manifest = legacy(tmp_path, video(2) + doc_records(), [doc_node()])
    store.import_legacy_index(load_legacy(index, manifest))
    again = store.import_legacy_index(load_legacy(index, manifest))
    assert (again.documents_new, again.chunks_new) == (0, 0)
    assert (again.documents_existing, again.chunks_existing) == (1, 4)
    assert counts(engine) == (1, 4, 4)


def test_dry_run_reports_without_writing_and_matches_the_real_run(store, engine, tmp_path):
    index, manifest = legacy(tmp_path, video(2) + doc_records(), [doc_node()])
    data = load_legacy(index, manifest)
    dry = store.import_legacy_index(data, dry_run=True)
    assert dry.dry_run and counts(engine) == (0, 0, 0)
    real = store.import_legacy_index(data)
    assert (dry.documents_new, dry.chunks_new, dry.video_chunks_new) == (real.documents_new, real.chunks_new, real.video_chunks_new)
    dry2 = store.import_legacy_index(data, dry_run=True)
    assert (dry2.chunks_new, dry2.chunks_existing) == (0, 4)


def test_only_new_chunks_are_added_on_a_later_import(store, engine, tmp_path):
    index, manifest = legacy(tmp_path, video(2))
    store.import_legacy_index(load_legacy(index, manifest))
    index2, manifest2 = legacy(tmp_path, video(3), name="bigger")
    report = store.import_legacy_index(load_legacy(index2, manifest2))
    assert (report.chunks_new, report.chunks_existing) == (1, 2) and counts(engine) == (0, 3, 3)


def test_import_and_embed_never_duplicate_each_other(store, engine, tmp_path):
    records = video(3)
    store.replace_video_chunks(lambda: Index(records=records, embeddings=index_store.normalise(embed_1024([r["text"] for r in records]))))
    index, manifest = legacy(tmp_path, records)
    report = store.import_legacy_index(load_legacy(index, manifest))
    assert (report.chunks_new, report.chunks_existing) == (0, 3) and counts(engine) == (0, 3, 3)


def test_originals_are_never_modified(store, tmp_path):
    index, manifest = legacy(tmp_path, video(1) + doc_records(), [doc_node()])
    before, names = digest(index, manifest), sorted(p.name for p in tmp_path.iterdir())
    store.import_legacy_index(load_legacy(index, manifest))
    store.import_legacy_index(load_legacy(index, manifest), dry_run=True)
    assert digest(index, manifest) == before and sorted(p.name for p in tmp_path.iterdir()) == names


def test_imported_data_is_searchable(store, tmp_path):
    index, manifest = legacy(tmp_path, video(2) + doc_records(), [doc_node()])
    store.import_legacy_index(load_legacy(index, manifest))
    hits = search(store.open_search(), embed_1024(["meeting notes budget"])[0], 5, 0.2)
    assert hits and hits[0].record["file_id"] == "d" * 32
    vid = search(store.open_search("video_01"), embed_1024(["clip 0 invoices toner"])[0], 5, 0.2)
    assert vid and vid[0].record["title"] == "video_01" and "file_id" not in vid[0].record


def test_chunks_without_a_manifest_entry_get_a_reconstructed_document(store, engine, tmp_path):
    index, manifest = legacy(tmp_path, doc_records())  # empty manifest
    report = store.import_legacy_index(load_legacy(index, manifest))
    assert report.documents_new == 1 and report.documents_reconstructed == 1 and counts(engine) == (1, 2, 2)
    with Session(engine) as s:
        doc = s.get(m.Document, "d" * 32)
        assert doc.name == "notes.txt" and doc.sha256 == "" and "Reconstructed" in doc.warnings[0]


def test_identical_content_already_indexed_elsewhere_is_not_duplicated(store, engine, tmp_path):
    other = "9" * 32
    store.add_file(doc_node(other, sha="a" * 64), [Chunk(other, other, "txt", "notes.txt", f"c{i} budget", Locator(), i) for i in range(2)],
                   embed_1024(["c0 budget", "c1 budget"]))
    index, manifest = legacy(tmp_path, doc_records(), [doc_node()])  # same sha256, different file_id
    report = store.import_legacy_index(load_legacy(index, manifest))
    assert (report.documents_skipped, report.documents_new, report.chunks_skipped, report.chunks_new) == (1, 0, 2, 0)
    assert any("same content" in w for w in report.warnings) and counts(engine) == (1, 2, 2)


def test_failed_manifest_entries_are_imported_as_documents_only(store, engine, tmp_path):
    failed = FileNode("e" * 32, "e" * 32, "bad.pdf", "/x/bad.pdf", "pdf", 5, "b" * 64, FileStatus.FAILED)
    index, manifest = legacy(tmp_path, video(1), [failed])
    report = store.import_legacy_index(load_legacy(index, manifest))
    assert report.documents_new == 1 and counts(engine) == (1, 1, 1)
    assert store.find_duplicate("b" * 64) is None  # failed files never count as duplicates


def test_a_database_error_rolls_back_the_whole_import(store, engine, tmp_path):
    records = video(3)
    records[2]["text"] = "bad \x00 byte"  # PostgreSQL text columns reject NUL
    index, manifest = legacy(tmp_path, records + doc_records(), [doc_node()])
    with pytest.raises(StorageError) as exc:
        store.import_legacy_index(load_legacy(index, manifest))
    assert "unused" not in str(exc.value)
    assert counts(engine) == (0, 0, 0)  # not even the documents or the good chunks


def test_a_different_embedding_model_is_refused_and_nothing_is_written(store, engine, pg_settings, tmp_path):
    index, manifest = legacy(tmp_path, video(2))
    store.import_legacy_index(load_legacy(index, manifest))
    other = PostgresStore(dataclasses.replace(pg_settings, embed_model="other-model"), engine=engine)
    index2, manifest2 = legacy(tmp_path, video(4), name="more")
    with pytest.raises(StorageError) as exc:
        other.import_legacy_index(load_legacy(index2, manifest2))
    assert "bge-m3" in str(exc.value) and counts(engine) == (0, 2, 2)


def test_unmigrated_database_is_reported(pg_settings, tmp_path):
    index, manifest = legacy(tmp_path, video(1))
    with schema_engine(migrate=False) as empty:
        with pytest.raises(StorageError) as exc:
            PostgresStore(pg_settings, engine=empty).import_legacy_index(load_legacy(index, manifest))
    assert "python -m app.db init" in str(exc.value)


def test_invalid_rows_are_skipped_and_reported_the_rest_imports(store, engine, tmp_path):
    records = video(3)
    records[1] = dict(records[1], text="")
    index, manifest = legacy(tmp_path, records)
    report = store.import_legacy_index(load_legacy(index, manifest))
    assert report.invalid_count == 1 and report.chunks_new == 2 and counts(engine) == (0, 2, 2)
    assert any("missing text" in w for w in report.warnings)


def test_cli_import_index_end_to_end(monkeypatch, store, engine, pg_settings, tmp_path, capsys):
    legacy(tmp_path, video(2) + doc_records(), [doc_node()], name="legacy")
    monkeypatch.setattr(cli, "get_settings", lambda: pg_settings)
    monkeypatch.setattr(cli, "get_store", lambda s: store)
    args = ["import-index", "--index", str(tmp_path / "legacy.joblib")]
    assert cli.main(args + ["--dry-run"]) == 0 and counts(engine) == (0, 0, 0)
    assert "would be added" in capsys.readouterr().out
    assert cli.main(args) == 0 and counts(engine) == (1, 4, 4)
    assert cli.main(args) == 0 and counts(engine) == (1, 4, 4)
    assert "4 already present" in capsys.readouterr().out
