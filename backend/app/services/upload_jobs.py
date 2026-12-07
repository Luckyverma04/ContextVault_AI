"""Phase 5 upload-job orchestration.

The executor keeps heavy ingestion off the HTTP request. The job row and object store are the
durable checkpoints; a later deployment can replace this executor with a worker queue without
changing the API contract.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
import uuid

from sqlalchemy import select

from app.core.config import Settings
from app.db.models import Document, UploadJob
from app.db.session import get_engine, get_session_factory
from app.ingestion import pipeline as ingest_pipeline
from app.services import ollama
from app.storage.object_store import ObjectStore, create_object_store
from app.storage.postgres_store import PostgresStore

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="contextvault-upload")


def _safe_name(name: str) -> str:
    """The original file name without directories, so the document keeps its real title."""
    cleaned = (name or "").replace("\\", "/").rsplit("/", 1)[-1].strip().replace("\x00", "")
    if cleaned in {"", ".", ".."}:
        return "upload.bin"
    if len(cleaned) > 200:
        suffix = Path(cleaned).suffix[:20]
        cleaned = cleaned[: 200 - len(suffix)] + suffix
    return cleaned


def _set_status(job_id: uuid.UUID, settings: Settings, status: str, *, document_id: str | None = None,
                **values: object) -> None:
    with get_session_factory()() as session:  # shared pool: no engine is built per update
        job = session.get(UploadJob, job_id)
        if job is not None:
            if document_id and job.owner_id is not None:
                document = session.get(Document, document_id)
                if document is not None and document.owner_id == job.owner_id:
                    document.extra_metadata = {**(document.extra_metadata or {}), "preview_upload_job": str(job.id)}
            job.status = status
            for key, value in values.items():
                setattr(job, key, value)
            session.commit()


def process_upload_job(job_id: uuid.UUID, settings: Settings) -> None:
    """Ingest one completed object and persist READY/FAILED without blocking the API request."""
    engine = get_engine()
    factory = get_session_factory()
    object_store: ObjectStore | None = None
    temp_dir: str | None = None
    try:
        with factory() as session:
            job = session.get(UploadJob, job_id)
            if job is None:
                return
            job.status = "PROCESSING"
            session.commit()
            owner_id = job.owner_id
            object_key = job.object_key
            original_name = job.original_name

        object_store = create_object_store(settings)
        temp_dir = tempfile.mkdtemp(prefix="contextvault-job-")
        temp_path = Path(temp_dir) / _safe_name(original_name)  # keep the real name: it becomes the title
        with object_store.open_object(object_key) as source, temp_path.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)

        store = PostgresStore(settings, engine=engine, owner_id=owner_id)
        try:
            report = ingest_pipeline.ingest_paths([temp_path], settings, ollama.embed_texts, store=store)
            outcome = report.outcomes[0] if report.outcomes else None
            if outcome is None or outcome.status.value in {"failed", "skipped"}:
                message = outcome.message if outcome is not None else "No file was processed."
                _set_status(job_id, settings, "FAILED", error_message=message)
            else:
                _set_status(
                    job_id, settings, "READY", completed_at=datetime.now(timezone.utc), error_message=None,
                    document_id=outcome.file_id,
                )
        finally:
            store.close()
    except Exception as exc:  # worker boundary: persist a safe message and keep the process alive
        _set_status(job_id, settings, "FAILED", error_message=str(exc)[:1000])
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def enqueue_upload(job_id: uuid.UUID, settings: Settings) -> None:
    _executor.submit(process_upload_job, job_id, settings)
