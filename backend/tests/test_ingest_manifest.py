import json

import pytest

from app.ingestion.manifest import MANIFEST_VERSION, Manifest, ManifestError
from app.ingestion.models import ErrorCode, FileNode, FileStatus


def node(fid="f1", sha="a" * 64, status=FileStatus.INDEXED, path="/x/a.txt", name="a.txt"):
    return FileNode(file_id=fid, root_file_id=fid, name=name, source_path=path, source_type="txt",
                    size_bytes=1, sha256=sha, status=status)


def test_missing_manifest_is_empty(tmp_path):
    m = Manifest.load(tmp_path / "manifest.json")
    assert len(m) == 0 and m.roots() == []


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "sub" / "manifest.json"
    m = Manifest.load(path)
    m.add(node("f1"))
    m.add(node("f2", sha="b" * 64, status=FileStatus.FAILED))
    m.save()
    again = Manifest.load(path)
    assert [n.file_id for n in again] == ["f1", "f2"]
    assert again.get("f2").status == FileStatus.FAILED
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == MANIFEST_VERSION


def test_dirty_flag_tracks_unsaved_changes(tmp_path):
    m = Manifest.load(tmp_path / "manifest.json")
    assert m.dirty is False
    m.add(node())
    assert m.dirty is True
    m.save()
    assert m.dirty is False


def test_save_leaves_no_temp_files(tmp_path):
    m = Manifest.load(tmp_path / "manifest.json")
    m.add(node())
    m.save()
    m.save()
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_corrupt_manifest_is_reported_and_not_overwritten(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ManifestError, match="NOT modified"):
        Manifest.load(path)
    assert path.read_text(encoding="utf-8") == "{ not json"


def test_newer_manifest_version_is_refused(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"version": MANIFEST_VERSION + 1, "files": []}), encoding="utf-8")
    with pytest.raises(ManifestError, match="newer"):
        Manifest.load(path)


def test_find_indexed_by_sha_ignores_failed(tmp_path):
    m = Manifest(tmp_path / "m.json")
    m.add(node("f1", sha="c" * 64, status=FileStatus.FAILED))
    assert m.find_indexed_by_sha256("c" * 64) is None
    m.add(node("f2", sha="c" * 64))
    assert m.find_indexed_by_sha256("c" * 64).file_id == "f2"


def test_repeated_failures_for_same_file_do_not_pile_up(tmp_path):
    m = Manifest(tmp_path / "m.json")
    for i in range(3):
        n = node(f"f{i}", status=FileStatus.FAILED)
        n.error_code = ErrorCode.CORRUPT_FILE
        m.add(n)
    assert len(m) == 1 and m.get("f2") is not None


def test_indexed_nodes_are_never_replaced_by_name_or_path(tmp_path):
    m = Manifest(tmp_path / "m.json")
    m.add(node("f1", sha="a" * 64))
    m.add(node("f2", sha="b" * 64))  # same path and name, different content
    assert len(m) == 2
