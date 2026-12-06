"""Regression tests for the post-Phase-6 review fixes (no database needed)."""
import dataclasses
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from app.api import auth as api_auth  # noqa: E402
from app.api import main as api_main  # noqa: E402
from app.auth.security import JWTCodec, PasswordHasher  # noqa: E402
from app.auth.service import AuthService  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.services import upload_jobs  # noqa: E402
from app.storage.base import StorageError  # noqa: E402


class CountingHasher(PasswordHasher):
    def __init__(self):
        super().__init__()
        self.hash_calls = 0

    def hash(self, password):
        self.hash_calls += 1
        return super().hash(password)


def test_auth_service_does_not_run_scrypt_when_created():
    hasher = CountingHasher()
    AuthService(JWTCodec("x" * 32), hasher=hasher)
    assert hasher.hash_calls == 0


def test_dummy_hash_is_built_once_and_only_when_needed():
    hasher = CountingHasher()
    service = AuthService(JWTCodec("x" * 32), hasher=hasher)
    first = service._timing_dummy_hash()
    assert service._timing_dummy_hash() == first and hasher.hash_calls == 1


def test_auth_service_is_shared_between_requests():
    settings = Settings(auth_jwt_secret="x" * 32)
    assert api_auth.build_auth_service(settings) is api_auth.build_auth_service(settings)
    other = dataclasses.replace(settings, auth_jwt_secret="y" * 32)
    assert api_auth.build_auth_service(other) is not api_auth.build_auth_service(settings)


def test_auth_service_requires_a_secret():
    with pytest.raises(RuntimeError):
        api_auth.build_auth_service(Settings(auth_jwt_secret=None))


@pytest.mark.parametrize("raw, expected", [
    ("report.pdf", "report.pdf"),
    ("../../etc/passwd", "passwd"),
    ("C:\\Users\\me\\notes.docx", "notes.docx"),
    ("", "upload.bin"),
    (None, "upload.bin"),
    ("..", "upload.bin"),
    ("  spaced name.txt  ", "spaced name.txt"),
])
def test_upload_names_keep_the_real_file_name(raw, expected):
    assert api_main._safe_upload_name(raw) == expected
    assert upload_jobs._safe_name(raw or "") == expected


def test_long_upload_names_keep_their_extension():
    name = api_main._safe_upload_name("a" * 500 + ".pdf")
    assert len(name) <= 200 and name.endswith(".pdf")


def test_citations_carry_timestamp_and_page_metadata():
    source = SimpleNamespace(ref=1, title="lec.mp4", number="01", file_id="f" * 32, score=0.9,
                             start=12.5, end=40.0, source_type="video", locator_label="00:12")
    cite = api_main._citation(source)
    assert cite["start"] == 12.5 and cite["end"] == 40.0
    assert cite["source_type"] == "video" and cite["locator_label"] == "00:12"
    assert {"ref", "title", "file_id", "score"} <= set(cite)  # old keys are unchanged


def test_unusable_database_is_503_but_empty_index_is_404():
    assert api_main._storage_http_status(StorageError("PostgreSQL storage is not ready (x). Run: python -m app.db init")) == 503
    assert api_main._storage_http_status(StorageError("PostgreSQL error while searching: boom")) == 503
    assert api_main._storage_http_status(StorageError("The PostgreSQL database has no indexed chunks yet.")) == 404
