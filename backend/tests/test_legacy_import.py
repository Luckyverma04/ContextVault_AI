"""Legacy index loading/validation and the `import-index` / `db-health` CLI wiring.

None of this needs PostgreSQL or SQLAlchemy: the loader only reads files, and the CLI tests use a
fake store. The database half is covered by tests/test_storage_postgres_import.py.
"""
import dataclasses
import hashlib
import sys
import types

import joblib
import numpy as np
import pytest

from app import cli
from app.ingestion.manifest import Manifest, ManifestError
from app.ingestion.models import FileNode, FileStatus
from app.services.index_store import INDEX_VERSION, normalise
from app.storage.legacy_import import (
    ImportReport, LegacyImportError, legacy_chunk_keys, load_legacy,
)
from tests.conftest import fake_embed

DIM = 1024


def embed(texts):
    return normalise(fake_embed(texts, dim=DIM))


def video_records(n=2):
    return [
        {"chunk_id": i, "title": f"video_{i + 1:02d}", "number": f"{i + 1:02d}", "start": float(i * 10),
         "end": float(i * 10 + 5), "text": f"clip {i} talks about invoices and toner"}
        for i in range(n)
    ]


def write_index(path, records, vectors=None, version=None):
    payload = {"records": records, "embeddings": embed([r["text"] for r in records]) if vectors is None else vectors}
    if version is not None:
        payload["version"] = version
    joblib.dump(payload, path)
    return path


def doc_records(file_id="d" * 32, name="notes.txt", n=2):
    return [
        {"chunk_id": i, "title": name, "number": name, "start": 0.0, "end": 0.0, "text": f"notes line {i} budget",
         "chunk_key": f"{file_id}:{i}", "file_id": file_id, "root_file_id": file_id, "source_type": "txt",
         "locator": {"line_start": i + 1, "line_end": i + 1}}
        for i in range(n)
    ]


def node(file_id="d" * 32, name="notes.txt", chunks=2, sha="a" * 64):
    return FileNode(file_id, file_id, name, "/x/" + name, "txt", 10, sha, FileStatus.INDEXED, chunk_count=chunks)


def write_manifest(path, nodes):
    m = Manifest(path)
    for n in nodes:
        m.add(n)
    m.save()
    return path


def digest(*paths):
    return [hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None for p in paths]


# ---- keys --------------------------------------------------------------------------------
def test_keys_are_deterministic_and_independent_of_position():
    recs = video_records(3)
    keys = legacy_chunk_keys(recs)
    assert keys == legacy_chunk_keys(recs) and len(set(keys)) == 3
    assert all(k.startswith("legacy:") for k in keys)
    assert legacy_chunk_keys(list(reversed(recs)))[::-1] == keys  # same passage -> same key


def test_identical_records_get_distinct_suffixed_keys():
    rec = video_records(1)[0]
    keys = legacy_chunk_keys([rec, dict(rec), dict(rec)])
    assert len(set(keys)) == 3 and keys[1].endswith("-1") and keys[2].endswith("-2")


def test_key_ignores_chunk_id_but_not_content():
    a = video_records(1)[0]
    assert legacy_chunk_keys([a]) == legacy_chunk_keys([dict(a, chunk_id=99)])
    assert legacy_chunk_keys([a]) != legacy_chunk_keys([dict(a, text="different")])


# ---- loading: happy paths ------------------------------------------------------------------
def test_loads_a_v1_video_index_without_manifest(tmp_path):
    index = write_index(tmp_path / "index.joblib", video_records())  # no "version" key = v1
    data = load_legacy(index, tmp_path / "index.manifest.json")
    assert data.records_in_file == 2 and len(data.chunks) == 2 and data.video_chunks == 2
    assert data.documents == [] and not data.manifest_found and data.invalid_count == 0
    assert all(c.file_id is None and c.key.startswith("legacy:") for c in data.chunks)
    assert all(c.vector.shape == (DIM,) and abs(float(np.linalg.norm(c.vector)) - 1) < 1e-4 for c in data.chunks)
    assert data.chunks[0].record["title"] == "video_01" and data.chunks[0].record["end"] == 5.0  # preserved


def test_loads_v2_index_with_manifest_and_keeps_ids_and_metadata(tmp_path):
    recs = video_records(1) + doc_records()
    index = write_index(tmp_path / "index.joblib", recs, version=INDEX_VERSION)
    manifest = write_manifest(tmp_path / "index.manifest.json", [node()])
    data = load_legacy(index, manifest)
    assert data.video_chunks == 1 and data.document_chunks == 2 and data.manifest_found
    assert [d.file_id for d in data.documents] == ["d" * 32] and not data.reconstructed
    doc_chunks = [c for c in data.chunks if c.file_id]
    assert [c.key for c in doc_chunks] == ["d" * 32 + ":0", "d" * 32 + ":1"]
    assert doc_chunks[0].record["locator"] == {"line_start": 1, "line_end": 1}
    assert doc_chunks[0].record["source_type"] == "txt" and doc_chunks[0].record["title"] == "notes.txt"
    assert data.warnings == []


def test_manifest_entries_without_chunks_are_carried_over(tmp_path):
    failed = FileNode("e" * 32, "e" * 32, "bad.pdf", "/x/bad.pdf", "pdf", 5, "b" * 64, FileStatus.FAILED)
    index = write_index(tmp_path / "index.joblib", video_records())
    manifest = write_manifest(tmp_path / "index.manifest.json", [failed])
    data = load_legacy(index, manifest)
    assert [d.file_id for d in data.documents] == ["e" * 32]


def test_document_chunks_without_a_manifest_entry_are_reconstructed_with_a_warning(tmp_path):
    index = write_index(tmp_path / "index.joblib", doc_records(), version=INDEX_VERSION)
    data = load_legacy(index, tmp_path / "missing.manifest.json")
    doc = data.documents[0]
    assert data.reconstructed == {"d" * 32} and doc.name == "notes.txt" and doc.sha256 == ""
    assert doc.status == FileStatus.INDEXED and doc.chunk_count == 2 and doc.source_type == "txt"
    assert any("no manifest" in w for w in data.warnings)


def test_chunk_count_mismatch_with_manifest_is_a_warning_not_an_error(tmp_path):
    index = write_index(tmp_path / "index.joblib", doc_records(n=2), version=INDEX_VERSION)
    manifest = write_manifest(tmp_path / "m.json", [node(chunks=5)])
    data = load_legacy(index, manifest)
    assert len(data.chunks) == 2 and any("lists 5" in w for w in data.warnings)


def test_vectors_that_are_not_unit_length_are_normalised_and_flagged(tmp_path):
    recs = video_records(2)
    index = write_index(tmp_path / "index.joblib", recs, vectors=embed([r["text"] for r in recs]) * 3.0)
    data = load_legacy(index, tmp_path / "m.json")
    assert all(abs(float(np.linalg.norm(c.vector)) - 1) < 1e-4 for c in data.chunks)
    assert any("not unit length" in w for w in data.warnings)


# ---- loading: row-level problems are skipped and counted -------------------------------------
def test_bad_rows_are_skipped_and_reported_good_rows_survive(tmp_path):
    recs = video_records(5)
    recs[1] = dict(recs[1], text="   ")            # no text
    del recs[2]["title"]                             # no title
    vectors = embed([r["text"] for r in video_records(5)])
    vectors[3, 7] = np.nan                           # NaN embedding
    vectors[4] = 0.0                                 # all-zero embedding
    index = write_index(tmp_path / "index.joblib", recs, vectors=vectors)
    data = load_legacy(index, tmp_path / "m.json")
    assert len(data.chunks) == 1 and data.invalid_count == 4 and data.records_in_file == 5
    assert data.chunks[0].record["title"] == "video_01"
    joined = " | ".join(data.invalid)
    assert "missing text" in joined and "missing title" in joined and "NaN" in joined and "all zeros" in joined


def test_duplicate_chunk_keys_in_the_file_are_skipped(tmp_path):
    recs = doc_records(n=2)
    recs[1]["chunk_key"] = recs[0]["chunk_key"]
    index = write_index(tmp_path / "index.joblib", recs, version=INDEX_VERSION)
    data = load_legacy(index, tmp_path / "m.json")
    assert len(data.chunks) == 1 and data.invalid_count == 1 and "more than once" in data.invalid[0]


def test_missing_chunk_key_is_derived_from_file_id_and_order(tmp_path):
    recs = doc_records(n=2)
    for r in recs:
        del r["chunk_key"]
    data = load_legacy(write_index(tmp_path / "index.joblib", recs, version=INDEX_VERSION), tmp_path / "m.json")
    assert [c.key for c in data.chunks] == ["d" * 32 + ":0", "d" * 32 + ":1"]


# ---- loading: structural problems abort ------------------------------------------------------
def test_missing_index_file(tmp_path):
    with pytest.raises(LegacyImportError, match="not found"):
        load_legacy(tmp_path / "nope.joblib", tmp_path / "m.json")


def test_corrupt_index_file_is_reported_and_left_untouched(tmp_path):
    bad = tmp_path / "index.joblib"
    bad.write_bytes(b"this is not a joblib file at all" * 5)
    before = digest(bad)
    with pytest.raises(LegacyImportError, match="could not be read"):
        load_legacy(bad, tmp_path / "m.json")
    assert digest(bad) == before


def test_truncated_index_file(tmp_path):
    good = write_index(tmp_path / "good.joblib", video_records())
    cut = tmp_path / "cut.joblib"
    cut.write_bytes(good.read_bytes()[:40])
    with pytest.raises(LegacyImportError, match="could not be read"):
        load_legacy(cut, tmp_path / "m.json")


def test_wrong_kind_of_file(tmp_path):
    p = tmp_path / "x.joblib"
    joblib.dump({"something": 1}, p)
    with pytest.raises(LegacyImportError, match="not a ContextVault index"):
        load_legacy(p, tmp_path / "m.json")


def test_wrong_embedding_dimension_names_the_expected_size(tmp_path):
    recs = video_records()
    index = write_index(tmp_path / "index.joblib", recs, vectors=normalise(fake_embed([r["text"] for r in recs], dim=256)))
    with pytest.raises(LegacyImportError) as exc:
        load_legacy(index, tmp_path / "m.json")
    assert "256" in str(exc.value) and "1024" in str(exc.value) and "bge-m3" in str(exc.value)


def test_record_and_embedding_counts_must_match(tmp_path):
    index = write_index(tmp_path / "index.joblib", video_records(3), vectors=embed(["a", "b"]))
    with pytest.raises(LegacyImportError, match="inconsistent"):
        load_legacy(index, tmp_path / "m.json")


def test_index_from_a_newer_version_is_refused(tmp_path):
    index = write_index(tmp_path / "index.joblib", video_records(), version=INDEX_VERSION + 1)
    with pytest.raises(LegacyImportError, match="newer"):
        load_legacy(index, tmp_path / "m.json")


def test_empty_index_has_nothing_to_import(tmp_path):
    p = tmp_path / "index.joblib"
    joblib.dump({"records": [], "embeddings": np.zeros((0, 0), dtype=np.float32)}, p)
    with pytest.raises(LegacyImportError, match="no chunks"):
        load_legacy(p, tmp_path / "m.json")


def test_every_row_invalid_is_an_error(tmp_path):
    recs = [dict(r, text="") for r in video_records(2)]
    with pytest.raises(LegacyImportError, match="no valid chunks"):
        load_legacy(write_index(tmp_path / "index.joblib", recs), tmp_path / "m.json")


def test_corrupt_manifest_aborts_and_modifies_nothing(tmp_path):
    index = write_index(tmp_path / "index.joblib", video_records())
    manifest = tmp_path / "index.manifest.json"
    manifest.write_text("{ not json", encoding="utf-8")
    before = digest(index, manifest)
    with pytest.raises(ManifestError, match="unreadable"):
        load_legacy(index, manifest)
    assert digest(index, manifest) == before


def test_loading_never_modifies_or_creates_files(tmp_path):
    index = write_index(tmp_path / "index.joblib", video_records(1) + doc_records(), version=INDEX_VERSION)
    manifest = write_manifest(tmp_path / "index.manifest.json", [node()])
    before, names = digest(index, manifest), sorted(p.name for p in tmp_path.iterdir())
    load_legacy(index, manifest)
    assert digest(index, manifest) == before and sorted(p.name for p in tmp_path.iterdir()) == names


# ---- report ----------------------------------------------------------------------------------
def test_report_summary_wording_for_dry_run_and_real_run():
    dry = ImportReport(dry_run=True, records_in_file=3, documents_new=1, chunks_new=3, video_chunks_new=1)
    text = "\n".join(dry.summary_lines())
    assert "would be added" in text and "nothing was written" in text
    real = ImportReport(dry_run=False, records_in_file=3, chunks_existing=3, invalid_count=1, chunks_skipped=1)
    text = "\n".join(real.summary_lines())
    assert "added" in text and "would" not in text and "1 invalid" in text and "3 already present" in text


# ---- CLI: import-index -------------------------------------------------------------------------
@pytest.fixture
def legacy_files(tmp_path, settings):
    index = write_index(settings.index_path, video_records(2), version=INDEX_VERSION)
    return index, settings.manifest_file


def test_cli_dry_run_on_file_backend_validates_without_writing(monkeypatch, settings, legacy_files, capsys):
    index, manifest = legacy_files
    before, names = digest(index, manifest), sorted(p.name for p in index.parent.iterdir())
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["import-index", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "2 chunk(s)" in out and "would be added" in out and "not consulted" in out
    assert digest(index, manifest) == before and sorted(p.name for p in index.parent.iterdir()) == names


def test_cli_real_import_needs_the_postgres_backend(monkeypatch, settings, legacy_files, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["import-index"]) == 1
    err = capsys.readouterr().err
    assert "STORAGE_BACKEND=postgres" in err and "python -m app.db init" in err


def test_cli_import_with_a_missing_index_explains(monkeypatch, settings, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["import-index", "--dry-run"]) == 1
    assert "not found" in capsys.readouterr().err


def test_cli_import_reports_a_corrupt_index_cleanly(monkeypatch, settings, capsys):
    settings.index_path.write_bytes(b"garbage" * 10)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["import-index"]) == 1
    assert "could not be read" in capsys.readouterr().err


class FakePgStore:
    backend_name = "postgres"
    location = "PostgreSQL (u:***@host/db)"

    def __init__(self):
        self.calls, self.closed = [], False

    def import_legacy_index(self, data, dry_run=False):
        self.calls.append((len(data.chunks), dry_run))
        return ImportReport(dry_run=dry_run, records_in_file=data.records_in_file, chunks_new=len(data.chunks),
                            video_chunks_new=data.video_chunks)

    def close(self):
        self.closed = True


@pytest.mark.parametrize("flag", [[], ["--dry-run"]])
def test_cli_import_hands_validated_data_to_the_store_and_closes_it(monkeypatch, settings, legacy_files, capsys, flag):
    pg = dataclasses.replace(settings, storage_backend="postgres", database_url="postgresql://u:p@h/d")
    store = FakePgStore()
    monkeypatch.setattr(cli, "get_settings", lambda: pg)
    monkeypatch.setattr(cli, "get_store", lambda s: store)
    assert cli.main(["import-index", *flag]) == 0
    assert store.calls == [(2, bool(flag))] and store.closed
    out = capsys.readouterr().out
    assert "PostgreSQL (u:***@host/db)" in out and "p@h" not in out


def test_cli_import_accepts_explicit_paths(monkeypatch, settings, tmp_path, capsys):
    other = write_index(tmp_path / "elsewhere.joblib", video_records(1))
    write_manifest(tmp_path / "elsewhere.manifest.json", [])
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["import-index", "--index", str(other), "--dry-run"]) == 0
    assert "1 chunk(s)" in capsys.readouterr().out


# ---- CLI: db-health alias -------------------------------------------------------------------------
def test_db_health_is_an_alias_for_db_check(monkeypatch, settings):
    calls = []
    fake = types.ModuleType("app.db.__main__")
    fake.main = lambda argv=None: calls.append(argv) or 0
    monkeypatch.setitem(sys.modules, "app.db.__main__", fake)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["db-health"]) == 0 and calls == [["check"]]


def test_db_health_without_database_packages_explains(monkeypatch, settings, capsys):
    monkeypatch.setitem(sys.modules, "app.db.__main__", None)  # makes the import raise ImportError
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["db-health"]) == 1
    assert "PostgreSQL packages" in capsys.readouterr().err
