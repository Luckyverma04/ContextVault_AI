import io
from types import SimpleNamespace
import uuid

from fastapi import HTTPException
import pytest

from app.api import main
from app.db.models import Document, UploadJob


@pytest.fixture
def linked_file(monkeypatch):
    owner = SimpleNamespace(id=uuid.uuid4(), is_admin=False)
    job = UploadJob(id=uuid.uuid4(), owner_id=owner.id, object_key="stored/report.pdf", status="READY")
    document = Document(
        file_id="file-1", owner_id=owner.id, source_type="pdf",
        extra_metadata={"preview_upload_job": str(job.id)},
    )
    rows = {(Document, document.file_id): document, (UploadJob, job.id): job}
    session = SimpleNamespace(get=lambda model, key: rows.get((model, key)))
    body = io.BytesIO(b"%PDF-1.7")

    def open_object(key):
        assert key == job.object_key
        return body

    monkeypatch.setattr(main, "create_object_store", lambda settings: SimpleNamespace(open_object=open_object))
    return owner, document, job, session, body


def test_preview_returns_private_pdf_from_linked_upload(linked_file, monkeypatch):
    owner, document, _, session, body = linked_file
    monkeypatch.setattr(main, "StreamingResponse", lambda chunks, **options: (b"".join(chunks), options))
    data, options = main.preview_document(document.file_id, owner, session, None)
    assert data == b"%PDF-1.7"
    assert options["media_type"] == "application/pdf"
    assert options["headers"]["Cache-Control"] == "private, no-store"
    assert body.closed


@pytest.mark.parametrize("problem", ["different owner", "different job owner", "legacy", "not ready", "unsupported"])
def test_preview_rejects_unavailable_sources(linked_file, problem):
    owner, document, job, session, body = linked_file
    if problem == "different owner":
        owner.id = uuid.uuid4()
        owner.is_admin = True
    elif problem == "different job owner":
        job.owner_id = uuid.uuid4()
    elif problem == "legacy":
        document.extra_metadata = {}
    elif problem == "not ready":
        job.status = "PROCESSING"
    else:
        document.source_type = "txt"
    with pytest.raises(HTTPException) as failure:
        main.preview_document(document.file_id, owner, session, None)
    assert failure.value.status_code == (415 if problem == "unsupported" else 404)
    assert body.tell() == 0
