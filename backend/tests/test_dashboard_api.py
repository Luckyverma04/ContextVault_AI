from types import SimpleNamespace
from io import BytesIO
from contextlib import nullcontext
import asyncio
import json
import uuid

from fastapi import HTTPException
import pytest
from sqlalchemy.dialects import postgresql

from app.api import main
from app.api.main import list_documents, list_uploads
from app.core.config import Settings
from app.db.models import Document, UploadJob
from app.services import ollama


@pytest.mark.parametrize("is_admin", [False, True])
def test_dashboard_lists_are_owner_scoped(is_admin):
    owner = SimpleNamespace(id=uuid.uuid4(), is_admin=is_admin)
    job = UploadJob(
        id=uuid.uuid4(), owner_id=owner.id, original_name="notes.txt",
        size_bytes=100, bytes_received=30, status="UPLOADING", multipart_parts=[{"part_number": 1}],
    )
    doc = Document(
        file_id="file-1", owner_id=owner.id, name="notes.txt", size_bytes=100,
        status="indexed", chunk_count=2,
    )

    class Session:
        def scalars(self, statement):
            model = statement.column_descriptions[0]["entity"]
            compiled = statement.compile(dialect=postgresql.dialect())
            assert f"WHERE {model.__tablename__}.owner_id =" in str(compiled)
            assert list(compiled.params.values()) == [owner.id]
            return [job] if model is UploadJob else [doc]

    assert list_documents(owner, Session()) == [{
        "id": "file-1", "name": "notes.txt", "status": "indexed", "size_bytes": 100,
        "chunks": 2, "error_message": None,
    }]
    assert list_uploads(owner, Session()) == [{
        "id": str(job.id), "name": "notes.txt", "status": "UPLOADING", "size_bytes": 100,
        "bytes_received": 30, "next_part": 2, "error_message": None,
    }]


def test_upload_uses_server_checkpoint_and_duplicate_completion_is_safe(tmp_path, monkeypatch):
    owner = SimpleNamespace(id=uuid.uuid4(), is_admin=False)
    jobs = []
    session = SimpleNamespace(add=jobs.append, commit=lambda: None)
    scheduled = []
    monkeypatch.setattr(main, "_visible_upload", lambda *_args, **_kwargs: jobs[0])
    monkeypatch.setattr(main, "enqueue_upload", lambda job_id, _, **_kwargs: scheduled.append(job_id))
    config = Settings(object_storage_path=tmp_path, object_storage_backend="local")

    def add(job):
        job.id, job.status, job.bytes_received = uuid.uuid4(), "UPLOADING", 0
        job.multipart_parts = []
        jobs.append(job)

    session.add = add
    fingerprint = "a" * 64
    main.create_upload_job(main.UploadCreateRequest(filename="notes.txt", size_bytes=6, fingerprint=fingerprint),
                           owner, session, config)
    job = jobs[0]
    first = main.upload_chunk(job.id, SimpleNamespace(file=BytesIO(b"abc")), 1, 0, owner, session, config)
    assert first["bytes_received"] == 3
    checkpoint = main.get_upload_status(job.id, owner, session)
    assert (checkpoint["fingerprint"], checkpoint["next_part"]) == (fingerprint, 2)
    with pytest.raises(HTTPException) as invalid:
        main.upload_chunk(job.id, SimpleNamespace(file=BytesIO(b"xyz")), 1, 0, owner, session, config)
    assert invalid.value.status_code == 409
    main.upload_chunk(job.id, SimpleNamespace(file=BytesIO(b"def")), 2, 3, owner, session, config)
    assert main.complete_upload(job.id, owner, session, config)["status"] == "UPLOADED"
    assert main.complete_upload(job.id, owner, session, config)["status"] == "UPLOADED"
    assert (tmp_path / job.object_key).read_bytes() == b"abcdef"
    assert scheduled == [job.id]
    assert job.engine_mode == "auto"
    assert len(job.multipart_upload_id) == 64


@pytest.mark.parametrize("finished", [True, False])
def test_ollama_stream_requires_a_completion_event(monkeypatch, finished):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self, **_kwargs):
            yield b'{"response":"hello "}'
            yield b'{"response":"world"}'
            if finished:
                yield b'{"done":true}'

    monkeypatch.setattr(ollama.requests, "post", lambda *_args, **_kwargs: Response())
    tokens = ollama.generate_tokens("prompt", Settings())
    assert next(tokens) == "hello "
    assert next(tokens) == "world"
    if finished:
        assert list(tokens) == []
    else:
        with pytest.raises(ollama.OllamaError, match="before completing"):
            next(tokens)


@pytest.mark.parametrize("revoked", [False, True])
def test_answer_stream_emits_final_result_and_rechecks_authorization(monkeypatch, revoked):
    owner = SimpleNamespace(id=uuid.uuid4(), token_version=1)
    actor = SimpleNamespace(id=owner.id, is_active=True, token_version=2 if revoked else 1)
    worker_session = SimpleNamespace(get=lambda _model, _id: actor)
    monkeypatch.setattr(main, "get_session_factory", lambda: lambda: nullcontext(worker_session))
    def tokens(*_args):
        yield "A "
        yield "result."

    monkeypatch.setattr(ollama, "generate_tokens", tokens)
    monkeypatch.setattr(main, "_ask", lambda *_args, generate: {"answer": generate("prompt", Settings())})
    auth_closed = []
    response = main.stream_answer(uuid.uuid4(), main.AskRequest(question="test"), owner,
                                  SimpleNamespace(close=lambda: auth_closed.append(True)), Settings())

    async def collect():
        return [json.loads(line) async for line in response.body_iterator if line.strip()]

    assert auth_closed == [True]
    events = asyncio.run(collect())
    if revoked:
        assert events == [{"type": "error", "status": 401, "detail": "Authentication required."}]
    else:
        assert events == [
            {"type": "delta", "text": "A "}, {"type": "delta", "text": "result."},
            {"type": "answer", "result": {"answer": "A result."}},
        ]
