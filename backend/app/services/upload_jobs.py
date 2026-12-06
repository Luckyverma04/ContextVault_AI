"""Phase 5 upload-job orchestration.

The executor keeps heavy ingestion off the HTTP request. The job row and object store are the
durable checkpoints; a later deployment can replace this executor with a worker queue without
changing the API contract.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import uuid

from sqlalchemy import select

from app.core.config import Settings
from app.db.models import UploadJob
from app.db.session import create_db_engine, create_session_factory
from app.ingestion import pipeline as ingest_pipeline
from app.services import ollama
from app.storage.object_store import ObjectStore, create_object_store
from app.storage.postgres_store import PostgresStore

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="contextvault-upload")


def _set_status(job_id: uuid.UUID, settings: Settings, status: str, **values: object) -> None:
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    try:
        with factory() as session:
            job = session.get(UploadJob, job_id)
            if job is not None:
                job.status = status
                for key, value in values.items():
                    setattr(job, key, value)
                session.commit()
    finally:
        engine.dispose()


def process_upload_job(job_id: uuid.UUID, settings: Settings) -> None:
    """Ingest one completed object and persist READY/FAILED without blocking the API request."""
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    object_store: ObjectStore | None = None
    temp_path: Path | None = None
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
        suffix = Path(original_name).suffix
        with object_store.open_object(object_key) as source, tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as target:
            temp_path = Path(target.name)
            while chunk := source.read(1024 * 1024):
                target.write(chunk)

        store = PostgresStore(settings, owner_id=owner_id)
        try:
            report = ingest_pipeline.ingest_paths([temp_path], settings, ollama.embed_texts, store=store)
            outcome = report.outcomes[0] if report.outcomes else None
            if outcome is None or outcome.status.value == "failed":
                message = outcome.message if outcome is not None else "No file was processed."
                _set_status(job_id, settings, "FAILED", error_message=message)
            else:
                _set_status(job_id, settings, "READY", completed_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc), error_message=None)
        finally:
            store.close()
    except Exception as exc:  # worker boundary: persist a safe message and keep the process alive
        _set_status(job_id, settings, "FAILED", error_message=str(exc)[:1000])
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        engine.dispose()


def enqueue_upload(job_id: uuid.UUID, settings: Settings) -> None:
    _executor.submit(process_upload_job, job_id, settings)
