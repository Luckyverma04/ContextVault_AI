from pathlib import Path

import pytest

from app.core.config import Settings
from app.storage.object_store import LocalObjectStore, ObjectStoreError, create_object_store


def test_local_object_store_resumes_and_reassembles_parts(tmp_path: Path):
    store = LocalObjectStore(tmp_path / "objects")
    upload = store.start_multipart("users/u1/file.bin")
    first = store.upload_part(upload, 1, b"hello ")
    second = store.upload_part(upload, 2, b"world")
    store.complete_multipart(upload, [(1, first), (2, second)])
    with store.open_object("users/u1/file.bin") as body:
        assert body.read() == b"hello world"


def test_local_object_store_abort_is_recoverable(tmp_path: Path):
    store = LocalObjectStore(tmp_path / "objects")
    upload = store.start_multipart("users/u1/aborted.bin")
    store.upload_part(upload, 1, b"partial")
    store.abort_multipart(upload)
    with pytest.raises(ObjectStoreError):
        store.open_object("users/u1/aborted.bin")


def test_object_store_rejects_unknown_backend(tmp_path: Path):
    with pytest.raises(ObjectStoreError, match="OBJECT_STORAGE_BACKEND"):
        create_object_store(Settings(object_storage_backend="unknown", object_storage_path=tmp_path))


def test_s3_configuration_does_not_require_import_until_selected(tmp_path: Path):
    store = create_object_store(Settings(object_storage_backend="local", object_storage_path=tmp_path))
    assert isinstance(store, LocalObjectStore)
