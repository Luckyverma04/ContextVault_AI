import dataclasses
import hashlib

import pytest

from app.core.config import Settings
from app.ingestion.models import ErrorCode, IngestionError
from app.ingestion.safety import (
    SafetyLimits, check_depth, check_file_size, check_zip_bomb, safe_join, sanitize_filename, sha256_file,
)
from tests.ingest_helpers import write_zip

LIMITS = SafetyLimits()


def test_approved_default_limits():
    s = Settings()
    limits = SafetyLimits.from_settings(s)
    assert limits.max_depth == 3
    assert limits.max_files_per_root == 200
    assert limits.max_expanded_bytes == 2 * 1024**3
    assert limits.max_compression_ratio == 100.0


def test_limits_follow_settings():
    limits = SafetyLimits.from_settings(dataclasses.replace(Settings(), max_nesting_depth=1, max_files_per_root=5))
    assert (limits.max_depth, limits.max_files_per_root) == (1, 5)


def test_sha256_matches_hashlib(tmp_path):
    data = b"abc" * 1_000_000  # larger than one read block
    p = tmp_path / "f.bin"
    p.write_bytes(data)
    assert sha256_file(p) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("name,expected", [
    ("report.pdf", "report.pdf"),
    ("a/b\\c.txt", "c.txt"),
    ("CON", "_CON"),
    ("nul.txt", "_nul.txt"),
    ("bad<>:name?.txt", "bad___name_.txt"),
    ("trailing. ", "trailing"),
    ("", "file"),
    ("...", "file"),
])
def test_sanitize_filename(name, expected):
    assert sanitize_filename(name) == expected


def test_sanitize_filename_truncates_but_keeps_extension():
    out = sanitize_filename("x" * 500 + ".pdf")
    assert len(out) <= 150 and out.endswith(".pdf")


def test_safe_join_accepts_normal_nested_paths(tmp_path):
    target = safe_join(tmp_path, "docs/sub/file.txt")
    assert target == tmp_path / "docs" / "sub" / "file.txt"
    assert safe_join(tmp_path, "./a.txt") == tmp_path / "a.txt"


@pytest.mark.parametrize("bad", [
    "../evil.txt", "a/../../evil.txt", "a\\..\\..\\evil.txt", "/etc/passwd", "C:\\Windows\\x", "C:evil.txt",
    "\\\\server\\share\\x", "//server/share/x", "bad\x00name", "", ".",
])
def test_safe_join_rejects_unsafe_paths(tmp_path, bad):
    with pytest.raises(IngestionError) as info:
        safe_join(tmp_path, bad)
    assert info.value.code == ErrorCode.UNSAFE_PATH


def test_check_depth():
    check_depth(3, LIMITS)
    with pytest.raises(IngestionError) as info:
        check_depth(4, LIMITS)
    assert info.value.code == ErrorCode.LIMIT_EXCEEDED


def test_check_file_size():
    check_file_size(LIMITS.max_file_bytes, LIMITS)
    with pytest.raises(IngestionError) as info:
        check_file_size(LIMITS.max_file_bytes + 1, LIMITS)
    assert info.value.code == ErrorCode.FILE_TOO_LARGE


def test_zip_bomb_by_compression_ratio(tmp_path):
    p = write_zip(tmp_path / "bomb.zip", {"zeros.bin": b"\x00" * (20 * 1024 * 1024)})
    with pytest.raises(IngestionError) as info:
        check_zip_bomb(p, LIMITS)
    assert info.value.code == ErrorCode.ARCHIVE_BOMB


def test_zip_bomb_made_of_many_small_entries_is_caught_by_overall_ratio(tmp_path):
    # every entry is under 1 MB (so the per-entry check ignores it) but the whole is ~1000:1
    p = write_zip(tmp_path / "many_small.zip", {f"z{i}.bin": b"\x00" * (900 * 1024) for i in range(6)})
    with pytest.raises(IngestionError, match="Overall compression ratio") as info:
        check_zip_bomb(p, LIMITS)
    assert info.value.code == ErrorCode.ARCHIVE_BOMB


def test_zip_bomb_by_expanded_size(tmp_path):
    p = write_zip(tmp_path / "big.zip", {"a.txt": b"hello world " * 1000})
    with pytest.raises(IngestionError) as info:
        check_zip_bomb(p, dataclasses.replace(LIMITS, max_expanded_bytes=1000))
    assert info.value.code == ErrorCode.ARCHIVE_BOMB


def test_zip_too_many_entries(tmp_path):
    p = write_zip(tmp_path / "many.zip", {f"f{i}.txt": b"x" for i in range(10)})
    with pytest.raises(IngestionError) as info:
        check_zip_bomb(p, dataclasses.replace(LIMITS, max_files_per_root=5))
    assert info.value.code == ErrorCode.LIMIT_EXCEEDED


def test_normal_zip_passes(tmp_path):
    import os
    p = write_zip(tmp_path / "ok.zip", {"a.txt": os.urandom(2048), "b.txt": b"plain text " * 50})
    check_zip_bomb(p, LIMITS)


def test_non_zip_is_corrupt(tmp_path):
    p = tmp_path / "x.zip"
    p.write_bytes(b"not a zip")
    with pytest.raises(IngestionError) as info:
        check_zip_bomb(p, LIMITS)
    assert info.value.code == ErrorCode.CORRUPT_FILE
