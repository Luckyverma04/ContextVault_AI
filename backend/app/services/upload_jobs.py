"""Phase 5 upload-job orchestration with live stage progress and crash recovery.

The executor keeps heavy ingestion off the HTTP request. The job row and object store are the
durable checkpoints; a later deployment can replace this executor with a worker queue without
changing the API contract.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import tempfile
from threading import Lock
import uuid

from sqlalchemy import select

from app.core.config import Settings, sync_runtime_settings_from_db
from app.db.models import Document, UploadJob
from app.db.session import get_engine, get_session_factory
from app.ingestion import pipeline as ingest_pipeline
from app.services import gemini, llm
from app.services.study_kit import generate_and_save_study_kit
from app.services.telemetry import log_ai_telemetry
from app.storage.object_store import ObjectStore, create_object_store
from app.storage.postgres_store import PostgresStore

log = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="contextvault-upload")
_progress_lock = Lock()
_job_progress: dict[str, dict[str, object]] = {}


def _safe_name(name: str) -> str:
    """The original file name without directories, so the document keeps its real title."""
    cleaned = (name or "").replace("\\", "/").rsplit("/", 1)[-1].strip().replace("\x00", "")
    if cleaned in {"", ".", ".."}:
        return "upload.bin"
    if len(cleaned) > 200:
        suffix = Path(cleaned).suffix[:20]
        cleaned = cleaned[: 200 - len(suffix)] + suffix
    return cleaned


def set_job_progress(job_id: uuid.UUID, stage: str, progress_pct: int, detail: str) -> None:
    with _progress_lock:
        _job_progress[str(job_id)] = {
            "stage": stage,
            "progress_pct": max(0, min(100, int(progress_pct))),
            "detail": detail,
        }


def get_job_progress(job_id: uuid.UUID | str) -> dict[str, object] | None:
    with _progress_lock:
        entry = _job_progress.get(str(job_id))
        return dict(entry) if entry is not None else None


def clear_job_progress(job_id: uuid.UUID | str) -> None:
    with _progress_lock:
        _job_progress.pop(str(job_id), None)


def _save_processing_metadata(job_id: uuid.UUID, values: dict[str, object], *, replace: bool = False) -> None:
    with get_session_factory()() as session:
        job = session.get(UploadJob, job_id)
        if job is not None:
            job.processing_metadata = dict(values) if replace else {**(job.processing_metadata or {}), **values}
            session.commit()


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


def process_upload_job(job_id: uuid.UUID, settings: Settings, engine_mode: str | None = None) -> None:
    """Ingest one completed object, generate its study kit, and persist READY/FAILED."""
    engine = get_engine()
    factory = get_session_factory()
    object_store: ObjectStore | None = None
    temp_dir: str | None = None
    try:
        with factory() as session:
            sync_runtime_settings_from_db(session)
            job = session.get(UploadJob, job_id)
            if job is None:
                return
            job.status = "PROCESSING"
            session.commit()
            owner_id = job.owner_id
            object_key = job.object_key
            original_name = job.original_name
            processing_metadata = dict(job.processing_metadata or {})

        set_job_progress(job_id, "downloading", 15, f"Preparing {original_name}...")
        object_store = create_object_store(settings)
        temp_dir = tempfile.mkdtemp(prefix="contextvault-job-")
        temp_path = Path(temp_dir) / _safe_name(original_name)  # keep the real name: it becomes the title
        with object_store.open_object(object_key) as source, temp_path.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)

        store = PostgresStore(settings, engine=engine, owner_id=owner_id)
        try:
            report = ingest_pipeline.ingest_paths(
                [temp_path],
                settings,
                llm.embed_texts,
                store=store,
                on_progress=lambda stage, pct, detail: set_job_progress(job_id, stage, min(88, pct), detail),
                media_checkpoint=processing_metadata.get("media_checkpoint"),
                save_media_checkpoint=lambda checkpoint: _save_processing_metadata(
                    job_id, {"media_checkpoint": checkpoint}
                ),
            )
            outcome = report.outcomes[0] if report.outcomes else None
            if outcome is None or outcome.status.value in {"failed", "skipped"}:
                message = outcome.message if outcome is not None else "No file was processed."
                set_job_progress(job_id, "failed", 0, message)
                _set_status(job_id, settings, "FAILED", error_message=message)
            else:
                if outcome.file_id:
                    _save_processing_metadata(job_id, {"document_id": outcome.file_id})
                    gen_settings = settings
                    normalized_mode = llm.normalize_mode_alias(engine_mode)
                    if normalized_mode in {"auto", "gemini", "ollama"}:
                        if normalized_mode == "gemini" and not settings.gemini_api_key:
                            raise ValueError("Cloud AI Engine API key is not configured for this upload.")
                        if normalized_mode != "gemini" or settings.gemini_api_key:
                            gen_settings = dataclasses.replace(settings, llm_provider=normalized_mode)
                    set_job_progress(
                        job_id,
                        "study_kit",
                        92,
                        "Creating summary, MCQs, flashcards & viva prep...",
                    )
                    try:
                        telemetry_events: list[dict] = []
                        with factory() as kit_session:
                            doc = kit_session.get(Document, outcome.file_id)
                            if doc is not None:
                                meta = dict(doc.extra_metadata or {})
                                meta["study_kit_status"] = "generating"
                                doc.extra_metadata = meta
                                kit_session.commit()
                                with gemini.telemetry_context("study_kit", telemetry_events.append), llm.failover_policy_context(
                                    permission_gated=True, auto_failover=True, task_type="study_kit",
                                ):
                                    kit = generate_and_save_study_kit(
                                        kit_session,
                                        doc,
                                        gen_settings,
                                        language=processing_metadata.get("language"),
                                    )
                                engine_tier = "local" if (kit.get("provider") in {"ollama", "local"}) else "cloud"
                                for ev in telemetry_events:
                                    log_ai_telemetry(
                                        kit_session,
                                        actor_user_id=owner_id,
                                        resource_id=outcome.file_id,
                                        step=str(ev.get("step") or "study_kit"),
                                        engine_tier=engine_tier,
                                        model_name=str(ev.get("model_name") or gen_settings.gemini_model),
                                        status=str(ev.get("status") or "ok"),
                                        duration_ms=int(ev.get("duration_ms") or 0),
                                        token_count=int(ev.get("token_count") or 0),
                                        fallback_used=str(ev.get("model_name") or "") != gen_settings.gemini_model,
                                        error_kind=ev.get("error_kind"),
                                    )
                                kit_session.commit()
                    except Exception as kit_exc:
                        log.warning("Study kit generation failed for %s: %s", outcome.file_id, kit_exc)
                        with factory() as err_session:
                            doc = err_session.get(Document, outcome.file_id)
                            if doc is not None:
                                meta = dict(doc.extra_metadata or {})
                                meta["study_kit_status"] = "failed"
                                meta["study_kit_error"] = llm.sanitize_error_message(kit_exc)[:300]
                                doc.extra_metadata = meta
                                err_session.commit()
                        _set_status(job_id, settings, "FAILED", error_message="Cloud AI Engine processing paused. Retry to resume saved progress.")
                        return

                set_job_progress(job_id, "ready", 100, f"Indexed {outcome.chunks} chunks · Study kit ready")
                _set_status(
                    job_id, settings, "READY", completed_at=datetime.now(timezone.utc), error_message=None,
                    document_id=outcome.file_id,
                )
                _save_processing_metadata(job_id, {}, replace=True)
        finally:
            store.close()
    except Exception as exc:  # worker boundary: persist a safe message and keep the process alive
        safe_error = llm.sanitize_error_message(exc)
        set_job_progress(job_id, "failed", 0, safe_error[:300])
        _set_status(job_id, settings, "FAILED", error_message=safe_error[:1000])
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def enqueue_upload(job_id: uuid.UUID, settings: Settings, *, engine_mode: str | None = None) -> None:
    set_job_progress(job_id, "queued", 5, "Queued for background indexing...")
    _executor.submit(process_upload_job, job_id, settings, engine_mode)


def recover_pending_jobs(settings: Settings) -> int:
    """Re-enqueue any UPLOADED or interrupted PROCESSING jobs after a server restart."""
    if settings.storage_backend != "postgres":
        return 0
    try:
        with get_session_factory()() as session:
            pending_jobs = list(
                session.scalars(
                    select(UploadJob).where(UploadJob.status.in_(["UPLOADED", "PROCESSING"]))
                )
            )
        for job in pending_jobs:
            enqueue_upload(job.id, settings, engine_mode=job.engine_mode)
        if pending_jobs:
            log.info("Recovered %d interrupted upload job(s).", len(pending_jobs))
        return len(pending_jobs)
    except Exception:
        log.warning("Could not check pending upload jobs on startup.", exc_info=True)
        return 0
