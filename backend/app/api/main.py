"""Minimal FastAPI application for authenticated API smoke tests and adapters."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, closing
import dataclasses
import logging
import json
import re
from datetime import datetime, timedelta, timezone
import hashlib
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Annotated, Literal
import uuid
from pathlib import Path
import tempfile
import shutil
import time
from collections.abc import Iterator

from fastapi import Depends, FastAPI, Form, HTTPException, Query, Request, status
from fastapi import UploadFile, File
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.api.auth import build_auth_service, get_current_user, get_db_session, require_admin
from app.auth.security import AuthenticationError
from app.core.config import (
    PROVIDER_SLOTS, Settings, get_db_setting, get_settings, is_vault_persisted, load_provider_vault,
    masked_api_key, persist_cloud_api_key, save_provider_vault, set_db_setting,
    sync_runtime_settings_from_db,
)
from app.db.models import AuditEvent, Conversation, Document, DocumentShare, UploadJob, User
from app.ingestion.detect import validate_upload_extension
from app.ingestion.models import FileStatus
from app.services.answering import answer_question
from app.services.history import add_message, record_audit
from app.services.semantic_cache import get_cached_answer, knowledge_fingerprint, put_cached_answer
from app.db.session import get_engine, get_session_factory
from app.services import gemini, interview, llm, model_router, ollama, openai_compat, sharing, telemetry, usage
from app.services.model_router import FailoverPermissionRequiredError
from app.services.study_kit import (
    STUDY_DECK_SOURCE_TYPE,
    evaluate_viva_answer,
    export_study_kit_anki_csv,
    export_study_kit_markdown,
    generate_and_save_study_kit,
    generate_multi_doc_study_kit,
    generate_weak_spot_drill,
    safe_export_filename,
)
from app.ingestion import pipeline as ingest_pipeline
from app.storage.base import StorageError
from app.storage.postgres_store import PostgresStore
from app.services.ollama import OllamaError
from app.services.gemini import GeminiError
from app.services.upload_jobs import enqueue_upload, get_job_progress, recover_pending_jobs
from app.storage.object_store import ObjectStoreError, create_object_store
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    cfg = get_settings()
    if cfg.storage_backend == "postgres":
        try:
            with get_session_factory()() as boot_session:
                sync_runtime_settings_from_db(boot_session)
                model_router.load_cooldowns(boot_session)
        except Exception:
            log.debug("Startup DB settings/cooldown hydration skipped.", exc_info=True)
    recover_pending_jobs(get_settings())
    yield


app = FastAPI(title="ContextVault AI API", lifespan=_lifespan)


@app.middleware("http")
async def _private_cache_control(request: Request, call_next):
    response = await call_next(request)
    if "Cache-Control" not in response.headers:
        response.headers["Cache-Control"] = "private, no-store"
    return response


@app.exception_handler(FailoverPermissionRequiredError)
async def _failover_permission_handler(_request: Request, exc: FailoverPermissionRequiredError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": str(exc),
            "code": exc.code,
            "cooldown_seconds": exc.cooldown_seconds,
            "failed_slot_id": exc.failed_slot_id,
            "failed_slot_label": exc.failed_slot_label,
            "available_backup_slot": exc.available_backup_slot,
            "backup_label": exc.backup_label,
        },
        headers={"Cache-Control": "private, no-store"},
    )


EngineMode = Literal["auto", "cloud", "local", "gemini", "ollama"]


class LoginRequest(BaseModel):
    email: str
    password: str


class AdminAiConfigUpdateRequest(BaseModel):
    cloud_api_key: str | None = None
    clear_key: bool = False
    test_connection: bool = False
    daily_limit: int | None = None
    auto_failover: bool | None = None
    allow_video_default: bool | None = None
    provider_updates: dict[str, dict] | None = None


class AdminAiKeyTestRequest(BaseModel):
    cloud_api_key: str | None = None
    provider_id: str | None = None
    model: str | None = None
    base_url: str | None = None


class DocumentShareRequest(BaseModel):
    email: str
    role: Literal["viewer", "editor"] = "viewer"


class LinkAccessRequest(BaseModel):
    role: Literal["viewer", "editor"] | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ConversationCreate(BaseModel):
    title: str = "New conversation"


class ConversationRename(BaseModel):
    title: str


class MessageCreate(BaseModel):
    content: str


class AskRequest(BaseModel):
    question: str
    mode: EngineMode | None = None
    source: str | None = None
    language: str | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class UploadCreateRequest(BaseModel):
    filename: str
    size_bytes: int
    content_type: str | None = None
    fingerprint: str | None = None
    allow_video_upload: bool | None = None
    language: str | None = None


class StudyKitRegenerateRequest(BaseModel):
    mode: EngineMode | None = None
    force_restart: bool = False
    language: str | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class UploadRetryRequest(BaseModel):
    force_restart: bool = False


class StudyProgressUpdate(BaseModel):
    quiz_score: int | None = None
    quiz_total: int | None = None
    mastered_card_ids: list[str] | None = None
    review_card_ids: list[str] | None = None
    needs_review_cards: list[str] | None = None
    missed_mcqs: list[str] | None = None
    viva_scores: dict[str, dict[str, object]] | None = None


class WeakSpotDrillRequest(BaseModel):
    mode: EngineMode | None = None
    language: str | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class StudyDeckCreateRequest(BaseModel):
    title: str
    file_ids: list[str]
    mode: EngineMode | None = None
    language: str | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class VivaEvaluateRequest(BaseModel):
    question: str
    model_answer: str
    user_answer: str
    citations: list[dict[str, object]] = Field(default_factory=list)
    mode: EngineMode | None = None
    question_id: str | None = None
    language: str | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class AudioInterviewStartRequest(BaseModel):
    tech_tags: list[str] = Field(default_factory=list)
    role_focus: str | None = None
    jd_text: str | None = None
    difficulty: Literal["Easy", "Medium", "Hard"] = "Medium"
    language: str | None = None
    mode: EngineMode | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class AudioInterviewPrefetchRequest(BaseModel):
    current_question: str
    last_user_answer: str = ""
    last_verdict: str = ""
    tech_tags: list[str] = Field(default_factory=list)
    jd_text: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    difficulty: Literal["Easy", "Medium", "Hard"] = "Medium"
    language: str | None = None
    mode: EngineMode | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class AudioInterviewTurnRequest(BaseModel):
    question: str
    expected_points: list[str] = Field(default_factory=list)
    user_answer: str
    tech_tags: list[str] = Field(default_factory=list)
    jd_text: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    difficulty: Literal["Easy", "Medium", "Hard"] = "Medium"
    language: str | None = None
    eval_only: bool = False
    mode: EngineMode | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class JdQuestionsRequest(BaseModel):
    jd_text: str
    difficulty: Literal["Easy", "Medium", "Hard"] = "Medium"
    language: str | None = None
    mode: EngineMode | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


class AskInsideQuestionRequest(BaseModel):
    context_type: str = "question"
    question_text: str
    user_follow_up: str
    model_answer: str = ""
    user_answer: str = ""
    language: str | None = None
    mode: EngineMode | None = None
    approved_fallback: bool = False
    target_slot_id: str | None = None


def _has_any_cloud_key(settings: Settings, session: Session | None = None) -> bool:
    if session is not None and hasattr(session, "get"):
        sync_runtime_settings_from_db(session)
    if settings.gemini_api_key:
        return True
    vault = load_provider_vault(session, settings)
    for pid in ("cloud_primary", "fast_edge", "backup_router", "deep_neural", "local_vault"):
        prov = (vault.get("providers") or {}).get(pid) or {}
        if prov.get("enabled") and any(k.get("enabled", True) and k.get("api_key") for k in (prov.get("keys") or [])):
            return True
    return False


def _llm_policy(
    session: Session | None,
    settings: Settings,
    *,
    task_type: str,
    payload: object | None = None,
):
    vault = load_provider_vault(session, settings)
    approved_fallback = bool(getattr(payload, "approved_fallback", False)) if payload is not None else False
    target_slot_id = getattr(payload, "target_slot_id", None) if payload is not None else None
    return llm.failover_policy_context(
        permission_gated=True,
        auto_failover=bool(vault.get("auto_failover", True)),
        approved_fallback=approved_fallback,
        target_slot_id=target_slot_id,
        task_type=task_type,
        vault=vault,
    )


def _with_dispatch_meta(data: dict[str, object]) -> dict[str, object]:
    """Attach white-labeled engine_used / failover_recovered metadata when populated."""
    info = llm.get_last_dispatch_info()
    if not info.get("engine_used"):
        return data
    return {
        **data,
        "engine_used": info["engine_used"],
        "failover_recovered": bool(info.get("failover_recovered", False)),
    }


def _resolve_gen_settings(settings: Settings, mode: str | None, session: Session | None = None) -> Settings:
    if session is not None and hasattr(session, "get"):
        sync_runtime_settings_from_db(session)
    effective_settings = settings
    if not effective_settings.gemini_api_key:
        vault = load_provider_vault(session, settings)
        primary_keys = ((vault.get("providers") or {}).get("cloud_primary") or {}).get("keys") or []
        db_key = next(
            (str(k.get("api_key") or "").strip() for k in primary_keys if k.get("enabled", True) and k.get("api_key")),
            None,
        )
        if db_key:
            effective_settings = dataclasses.replace(effective_settings, gemini_api_key=db_key)
    normalized = llm.normalize_mode_alias(mode)
    if normalized in {"auto", "gemini", "ollama"}:
        if normalized == "gemini" and not _has_any_cloud_key(effective_settings, session):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cloud AI Engine is not configured. Ask an administrator to add a Cloud AI API key.",
            )
        return dataclasses.replace(effective_settings, llm_provider=normalized)
    return effective_settings


def _open_store(settings: Settings, owner_id: uuid.UUID | None = None) -> PostgresStore:
    """A store on the process-wide connection pool.

    The engine is shared (and not disposed by `store.close()`), so a request never builds and tears
    down its own pool.
    """
    return PostgresStore(settings, engine=get_engine(), owner_id=owner_id)


def _safe_upload_name(filename: str | None) -> str:
    """The client's file name without any directory part, so documents keep their real title."""
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip().replace("\x00", "")
    if name in {"", ".", ".."}:
        return "upload.bin"
    if len(name) > 200:
        suffix = Path(name).suffix[:20]
        name = name[: 200 - len(suffix)] + suffix
    return name


def _citation(source) -> dict[str, object]:
    """Everything a client needs to link to the exact moment or page of a source."""
    return {
        "ref": source.ref,
        "title": source.title,
        "number": source.number,
        "file_id": source.file_id,
        "score": source.score,
        "start": source.start,
        "end": source.end,
        "source_type": source.source_type,
        "locator_label": source.locator_label,
    }


def _storage_http_status(exc: StorageError) -> int:
    """503 for an unusable/unreachable database, 409 for embedding-model mismatch, 404 for empty index."""
    message = str(exc)
    if "PostgreSQL error while" in message or "not ready" in message:
        return status.HTTP_503_SERVICE_UNAVAILABLE
    if "holds embeddings from model" in message:
        return status.HTTP_409_CONFLICT
    return status.HTTP_404_NOT_FOUND


def _visible_upload(session: Session, job_id: uuid.UUID, user: User, *, lock: bool = False) -> UploadJob | None:
    statement = select(UploadJob).where(UploadJob.id == job_id)
    if not user.is_admin:
        statement = statement.where(UploadJob.owner_id == user.id)
    if lock:
        statement = statement.with_for_update()
    return session.execute(statement).scalar_one_or_none()


def _upload_details(job: UploadJob) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": str(job.id), "name": job.original_name, "status": job.status,
        "bytes_received": job.bytes_received, "size_bytes": job.size_bytes,
        "next_part": len(job.multipart_parts or []) + 1, "error_message": job.error_message,
    }
    if job.status in {"UPLOADED", "PROCESSING"}:
        progress = get_job_progress(job.id)
        if progress is not None:
            payload.update(progress)
    return payload


@app.get("/uploads")
def list_uploads(
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, object]]:
    jobs = select(UploadJob).where(UploadJob.owner_id == user.id).order_by(UploadJob.created_at.desc())
    return [_upload_details(job) for job in session.scalars(jobs)]


def _document_to_dashboard_item(doc: Document, *, extra: dict[str, object] | None = None) -> dict[str, object]:
    item: dict[str, object] = {
        "id": doc.file_id, "name": doc.name, "status": doc.status, "size_bytes": doc.size_bytes,
        "chunks": doc.chunk_count, "error_message": doc.error_message,
    }
    meta = doc.extra_metadata or {}
    kit = meta.get("study_kit")
    if "study_kit_status" in meta or isinstance(kit, dict) or "study_progress" in meta:
        item["study_kit_status"] = meta.get("study_kit_status") or ("ready" if isinstance(kit, dict) else "pending")
        if isinstance(kit, dict):
            item["study_stats"] = {
                "mcqs": len(kit.get("mcqs") or []),
                "flashcards": len(kit.get("flashcards") or []),
                "viva": len(kit.get("viva_questions") or []),
            }
        if isinstance(meta.get("study_progress"), dict):
            item["study_progress"] = meta["study_progress"]
    if isinstance(meta, dict) and meta.get("link_access"):
        item["link_access"] = meta["link_access"]
    if extra:
        item.update(extra)
    return item


@app.get("/documents")
def list_documents(
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, object]]:
    documents = select(Document).where(Document.owner_id == user.id).order_by(Document.ingested_at.desc())
    results: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for doc in session.scalars(documents):
        if doc.source_type == STUDY_DECK_SOURCE_TYPE:
            continue
        seen_ids.add(doc.file_id)
        results.append(_document_to_dashboard_item(doc))

    for shared_doc, share_role in sharing.list_shared_documents(session, user, study_decks_only=False):
        if shared_doc.file_id in seen_ids:
            continue
        results.append(_document_to_dashboard_item(shared_doc, extra={"my_role": share_role, "access_group": "shared"}))
    return results


def _owned_document(
    session: Session,
    file_id: str,
    user: User,
    *,
    lock: bool = False,
    min_role: str = "viewer",
) -> Document:
    document = session.get(Document, file_id, with_for_update=True) if lock else session.get(Document, file_id)
    role, _ = sharing.role_for(session, document, user)
    if document is None or role is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if not sharing.has_min_role(role, min_role):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You need {min_role} access for this resource.",
        )
    return document


def _effective_daily_limit(session: Session, settings: Settings) -> int:
    if hasattr(session, "get"):
        try:
            raw = get_db_setting(session, "daily_limit")
            if raw is not None:
                return max(0, int(raw))
        except Exception:
            pass
    return max(0, int(getattr(settings, "daily_limit", 20)))


def _user_recent_start_timestamps(session: Session, user_id: uuid.UUID, *, days: int = 15) -> list[float]:
    if not isinstance(session, Session):
        return []
    since = datetime.now(timezone.utc) - timedelta(days=days)
    stmt = (
        select(AuditEvent.created_at)
        .where(
            AuditEvent.actor_user_id == user_id,
            AuditEvent.action == "usage.start",
            AuditEvent.created_at >= since,
        )
        .order_by(AuditEvent.created_at.asc())
    )
    return [ts.timestamp() for ts in session.scalars(stmt) if ts is not None]


def _enforce_daily_quota(session: Session, user: User, settings: Settings) -> None:
    if getattr(user, "is_admin", False) or not isinstance(session, Session):
        return
    limit = _effective_daily_limit(session, settings)
    if limit <= 0:
        return
    starts = _user_recent_start_timestamps(session, user.id, days=1)
    summary = usage.compute_usage(starts, limit, is_admin=False)
    if not summary.get("unlimited") and summary.get("left", 1) <= 0:
        clock = summary.get("next_free") or "later today"
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Daily generation limit ({limit} runs / 24h) reached. You can start more runs at {clock}.",
        )


def _record_usage_start(session: Session, user: User, resource_type: str, resource_id: str | None) -> None:
    if isinstance(session, Session):
        record_audit(
            session,
            actor_user_id=user.id,
            action="usage.start",
            resource_type=resource_type,
            resource_id=resource_id,
        )


def _flush_telemetry_events(
    session: Session,
    *,
    user: User | None,
    resource_id: str | None,
    events: list[dict],
    settings: Settings,
) -> None:
    actor_id = getattr(user, "id", None) if user is not None else None
    for ev in events:
        model_name = str(ev.get("model_name") or settings.gemini_model)
        telemetry.log_ai_telemetry(
            session,
            actor_user_id=actor_id,
            resource_id=resource_id,
            step=str(ev.get("step") or "generate"),
            engine_tier="local" if "ollama" in model_name.lower() else "cloud",
            model_name=model_name,
            status=str(ev.get("status") or "ok"),
            duration_ms=int(ev.get("duration_ms") or 0),
            token_count=int(ev.get("token_count") or 0),
            fallback_used=model_name != settings.gemini_model,
            error_kind=ev.get("error_kind"),
        )


def _public_kit(kit: object) -> dict[str, object] | None:
    if not isinstance(kit, dict):
        return None
    is_local = str(kit.get("provider") or "").lower() in {"ollama", "local"}
    return {
        **kit,
        "provider": "local" if is_local else "cloud",
        "model": "Local Vault v2" if is_local else "ContextVault Neural v2",
    }


@app.get("/documents/{file_id}/study-kit")
def get_study_kit(
    file_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user)
    meta = document.extra_metadata or {}
    raw_kit = meta.get("study_kit")
    raw_err = meta.get("study_kit_error")
    return {
        "file_id": document.file_id,
        "document_name": document.name,
        "status": meta.get("study_kit_status") or ("ready" if isinstance(raw_kit, dict) else "missing"),
        "error": llm.sanitize_error_message(raw_err) if raw_err else None,
        "study_kit": _public_kit(raw_kit),
        "progress": meta.get("study_progress") if isinstance(meta.get("study_progress"), dict) else {},
    }


@app.post("/documents/{file_id}/study-kit/regenerate")
def regenerate_study_kit(
    file_id: str,
    payload: StudyKitRegenerateRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, lock=True, min_role="editor")
    _enforce_daily_quota(session, user, settings)
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)
    if payload.force_restart:
        reset_meta = dict(document.extra_metadata or {})
        for key in ("study_kit", "study_kit_checkpoint", "study_kit_error", "study_kit_status"):
            reset_meta.pop(key, None)
        document.extra_metadata = reset_meta
        session.commit()
    telemetry_events: list[dict] = []
    try:
        with gemini.telemetry_context("study_kit", telemetry_events.append), _llm_policy(
            session, gen_settings, task_type="study_kit", payload=payload
        ):
            if document.source_type == STUDY_DECK_SOURCE_TYPE:
                from app.db.models import Chunk

                meta = document.extra_metadata or {}
                source_ids = [str(fid) for fid in (meta.get("deck_source_file_ids") or []) if str(fid).strip()]
                source_docs = [
                    doc for fid in source_ids
                    if (doc := session.get(Document, fid)) is not None and sharing.role_for(session, doc, user)[0] is not None
                ]
                chunks_by_doc = [
                    (
                        doc.name,
                        list(session.scalars(select(Chunk).where(Chunk.file_id == doc.file_id).order_by(Chunk.id))),
                    )
                    for doc in source_docs
                ]
                kit = generate_multi_doc_study_kit(
                    document.name, source_docs, chunks_by_doc, gen_settings, language=payload.language
                )
                updated_meta = dict(meta)
                updated_meta["study_kit"] = kit
                updated_meta["study_kit_status"] = "ready"
                updated_meta.pop("study_kit_error", None)
                document.extra_metadata = updated_meta
                _record_usage_start(session, user, "study_deck", document.file_id)
                _flush_telemetry_events(session, user=user, resource_id=document.file_id, events=telemetry_events, settings=gen_settings)
                session.commit()
            else:
                kit = generate_and_save_study_kit(session, document, gen_settings, language=payload.language)
                _record_usage_start(session, user, "document", document.file_id)
                _flush_telemetry_events(session, user=user, resource_id=document.file_id, events=telemetry_events, settings=gen_settings)
                session.commit()
    except FailoverPermissionRequiredError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    except (OllamaError, GeminiError) as exc:
        _flush_telemetry_events(session, user=user, resource_id=document.file_id, events=telemetry_events, settings=gen_settings)
        if isinstance(session, Session):
            session.commit()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None
    meta = document.extra_metadata or {}
    return {
        "file_id": document.file_id,
        "document_name": document.name,
        "status": "ready",
        "error": None,
        "study_kit": _public_kit(kit),
        "progress": meta.get("study_progress") if isinstance(meta.get("study_progress"), dict) else {},
    }


@app.put("/documents/{file_id}/study-progress")
def update_study_progress(
    file_id: str,
    payload: StudyProgressUpdate,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    if payload.quiz_score is not None or payload.quiz_total is not None:
        if payload.quiz_score is None or payload.quiz_total is None or payload.quiz_total <= 0:
            raise HTTPException(status_code=422, detail="quiz_score and a positive quiz_total must be provided together.")
        if payload.quiz_score < 0 or payload.quiz_score > payload.quiz_total:
            raise HTTPException(status_code=422, detail="quiz_score must be between 0 and quiz_total.")
    document = _owned_document(session, file_id, user, lock=True, min_role="editor")
    meta = dict(document.extra_metadata or {})
    progress = dict(meta["study_progress"]) if isinstance(meta.get("study_progress"), dict) else {}
    if payload.quiz_score is not None and payload.quiz_total:
        prev_best = int(progress.get("best_quiz_pct") or 0)
        pct = round((max(0, payload.quiz_score) / max(1, payload.quiz_total)) * 100)
        progress["last_quiz_score"] = payload.quiz_score
        progress["last_quiz_total"] = payload.quiz_total
        progress["best_quiz_pct"] = max(prev_best, pct)
        progress["attempts"] = int(progress.get("attempts") or 0) + 1
    if payload.mastered_card_ids is not None:
        progress["mastered_card_ids"] = payload.mastered_card_ids[:50]
    if payload.review_card_ids is not None or payload.needs_review_cards is not None:
        review_list = (
            payload.needs_review_cards
            if payload.needs_review_cards is not None
            else payload.review_card_ids
        ) or []
        progress["review_card_ids"] = list(dict.fromkeys(review_list))[:50]
        progress["needs_review_cards"] = progress["review_card_ids"]
    if payload.missed_mcqs is not None:
        progress["missed_mcqs"] = list(dict.fromkeys(payload.missed_mcqs))[:50]
    if payload.viva_scores is not None:
        existing_viva = dict(progress.get("viva_scores") or {})
        for qid, entry in list(payload.viva_scores.items())[:50]:
            if isinstance(entry, dict) and "score" in entry:
                try:
                    score = int(entry["score"])
                except (TypeError, ValueError):
                    raise HTTPException(status_code=422, detail="Each viva score must be an integer from 0 to 10.") from None
                if not 0 <= score <= 10:
                    raise HTTPException(status_code=422, detail="Each viva score must be an integer from 0 to 10.")
                existing_viva[str(qid)] = {"score": score, "verdict": str(entry.get("verdict") or "")}
        progress["viva_scores"] = existing_viva
    meta["study_progress"] = progress
    document.extra_metadata = meta
    session.commit()
    return {"file_id": document.file_id, "progress": progress}


@app.post("/documents/{file_id}/viva/evaluate")
def evaluate_viva(
    file_id: str,
    payload: VivaEvaluateRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    question = payload.question.strip()
    model_answer = payload.model_answer.strip()
    user_answer = payload.user_answer.strip()
    if not question or not model_answer or not user_answer:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question, model answer, and your answer must not be empty.",
        )
    if max(len(question), len(model_answer), len(user_answer)) > 12000:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question, model answer, and your answer must each be 12,000 characters or less.",
        )

    document = _owned_document(session, file_id, user, lock=True, min_role="editor")
    _enforce_daily_quota(session, user, settings)
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)
    telemetry_events: list[dict] = []
    try:
        with gemini.telemetry_context("viva_eval", telemetry_events.append), _llm_policy(
            session, gen_settings, task_type="viva_eval", payload=payload
        ):
            evaluation = evaluate_viva_answer(
                session,
                document,
                question=question,
                model_answer=model_answer,
                user_answer=user_answer,
                citations=payload.citations,
                language=payload.language,
                settings=gen_settings,
            )
    except FailoverPermissionRequiredError:
        raise
    except (OllamaError, GeminiError) as exc:
        _flush_telemetry_events(session, user=user, resource_id=getattr(document, "file_id", file_id), events=telemetry_events, settings=gen_settings)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None
    _flush_telemetry_events(session, user=user, resource_id=getattr(document, "file_id", file_id), events=telemetry_events, settings=gen_settings)

    meta = dict(document.extra_metadata or {})
    progress = dict(meta.get("study_progress") or {})
    if payload.question_id:
        viva_scores = dict(progress.get("viva_scores") or {})
        viva_scores[payload.question_id] = {
            "score": evaluation["score"],
            "verdict": evaluation["verdict"],
        }
        progress["viva_scores"] = viva_scores
        meta["study_progress"] = progress
        document.extra_metadata = meta
    record_audit(
        session,
        actor_user_id=user.id,
        action="viva.evaluated",
        resource_type="document",
        resource_id=document.file_id,
        metadata={"score": evaluation["score"], "verdict": evaluation["verdict"]},
    )
    session.commit()
    return _with_dispatch_meta({**evaluation, "progress": progress})


@app.post("/documents/{file_id}/study-kit/weak-spot-drill")
def weak_spot_drill(
    file_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: WeakSpotDrillRequest | None = None,
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, lock=True, min_role="editor")
    _enforce_daily_quota(session, user, settings)
    mode = payload.mode if payload is not None else None
    gen_settings = _resolve_gen_settings(settings, mode, session)
    telemetry_events: list[dict] = []

    try:
        with gemini.telemetry_context("weak_spot_drill", telemetry_events.append), _llm_policy(
            session, gen_settings, task_type="quiz", payload=payload
        ):
            drill = generate_weak_spot_drill(
                session,
                document,
                gen_settings,
                language=payload.language if payload is not None else None,
            )
    except FailoverPermissionRequiredError:
        raise
    except (OllamaError, GeminiError) as exc:
        _flush_telemetry_events(session, user=user, resource_id=getattr(document, "file_id", file_id), events=telemetry_events, settings=gen_settings)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None
    _flush_telemetry_events(session, user=user, resource_id=getattr(document, "file_id", file_id), events=telemetry_events, settings=gen_settings)

    record_audit(
        session,
        actor_user_id=user.id,
        action="study_kit.weak_spot_drill",
        resource_type="document",
        resource_id=document.file_id,
        metadata={
            "has_weak_spots": bool(drill.get("has_weak_spots")),
            "mcq_count": len(drill.get("mcqs") or []),
            "flashcard_count": len(drill.get("flashcards") or []),
        },
    )
    session.commit()
    return drill


def _deck_payload(deck: Document, *, include_kit: bool = False, session: Session | None = None) -> dict[str, object]:
    meta = deck.extra_metadata if isinstance(deck.extra_metadata, dict) else {}
    raw_kit = meta.get("study_kit") if isinstance(meta.get("study_kit"), dict) else None
    kit = _public_kit(raw_kit)
    payload: dict[str, object] = {
        "id": deck.file_id,
        "title": deck.name,
        "status": meta.get("study_kit_status") or ("ready" if kit else "missing"),
        "source_file_ids": list(meta.get("deck_source_file_ids") or []),
        "source_documents": list(meta.get("deck_source_documents") or []),
        "chunks": deck.chunk_count,
        "study_stats": {
            "mcqs": len(kit.get("mcqs") or []) if kit else 0,
            "flashcards": len(kit.get("flashcards") or []) if kit else 0,
            "viva": len(kit.get("viva_questions") or []) if kit else 0,
        },
        "progress": meta.get("study_progress") if isinstance(meta.get("study_progress"), dict) else {},
        "provider": kit.get("provider") if kit else None,
        "model": kit.get("model") if kit else None,
        "created_at": deck.created_at.isoformat() if deck.created_at else None,
    }
    if include_kit:
        payload["study_kit"] = kit
    if session is not None:
        payload["source_documents"] = [
            {**source, "deleted": session.get(Document, source.get("id")) is None}
            for source in payload["source_documents"] if isinstance(source, dict)
        ]
    return payload


@app.post("/study-decks", status_code=status.HTTP_201_CREATED)
def create_study_deck(
    payload: StudyDeckCreateRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    from app.db.models import Chunk

    title = payload.title.strip()
    if not title or len(title) > 160:
        raise HTTPException(status_code=422, detail="Deck title must be between 1 and 160 characters.")

    unique_ids = list(dict.fromkeys(fid.strip() for fid in payload.file_ids if fid and fid.strip()))
    if not 2 <= len(unique_ids) <= 5:
        raise HTTPException(status_code=422, detail="Select between 2 and 5 documents to combine into a Subject Study Deck.")

    _enforce_daily_quota(session, user, settings)
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)

    source_docs: list[Document] = []
    for fid in unique_ids:
        doc = session.get(Document, fid)
        if doc is None or doc.source_type == STUDY_DECK_SOURCE_TYPE or sharing.role_for(session, doc, user)[0] is None:
            raise HTTPException(status_code=404, detail=f"Document '{fid}' was not found.")
        if doc.status != FileStatus.INDEXED.value:
            raise HTTPException(status_code=422, detail=f"Document '{doc.name}' is not finished indexing yet.")
        source_docs.append(doc)

    chunks_by_doc = [
        (
            doc.name,
            list(session.scalars(select(Chunk).where(Chunk.file_id == doc.file_id).order_by(Chunk.id))),
        )
        for doc in source_docs
    ]
    telemetry_events: list[dict] = []
    try:
        with gemini.telemetry_context("multi_deck", telemetry_events.append), _llm_policy(
            session, gen_settings, task_type="study_kit", payload=payload
        ):
            kit = generate_multi_doc_study_kit(
                title, source_docs, chunks_by_doc, gen_settings, language=payload.language
            )
    except FailoverPermissionRequiredError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (OllamaError, GeminiError) as exc:
        _flush_telemetry_events(session, user=user, resource_id=None, events=telemetry_events, settings=gen_settings)
        raise HTTPException(status_code=503, detail=llm.sanitize_error_message(exc)) from None

    deck_id = f"deck-{uuid.uuid4().hex[:24]}"
    digest = hashlib.sha256((f"{user.id}:{title}:" + ",".join(unique_ids)).encode("utf-8")).hexdigest()
    deck = Document(
        file_id=deck_id,
        owner_id=user.id,
        root_file_id=deck_id,
        name=title,
        source_path=f"study-deck://{deck_id}",
        source_type=STUDY_DECK_SOURCE_TYPE,
        size_bytes=sum(doc.size_bytes for doc in source_docs),
        sha256=digest,
        status=FileStatus.INDEXED.value,
        chunk_count=sum(doc.chunk_count for doc in source_docs),
        extra_metadata={
            "study_kit": kit,
            "study_kit_status": "ready",
            "deck_source_file_ids": [doc.file_id for doc in source_docs],
            "deck_source_documents": [
                {"id": doc.file_id, "name": doc.name, "source_type": doc.source_type}
                for doc in source_docs
            ],
            "study_progress": {},
        },
    )
    session.add(deck)
    _flush_telemetry_events(session, user=user, resource_id=deck_id, events=telemetry_events, settings=gen_settings)
    _record_usage_start(session, user, "study_deck", deck_id)
    record_audit(
        session,
        actor_user_id=user.id,
        action="study_deck.created",
        resource_type="study_deck",
        resource_id=deck_id,
        metadata={"source_count": len(source_docs), "mcqs": len(kit.get("mcqs") or [])},
    )
    session.commit()
    return _deck_payload(deck, include_kit=True)


@app.get("/study-decks")
def list_study_decks(
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, object]]:
    stmt = (
        select(Document)
        .where(Document.owner_id == user.id, Document.source_type == STUDY_DECK_SOURCE_TYPE)
        .order_by(Document.created_at.desc())
    )
    items: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for deck in session.scalars(stmt):
        seen_ids.add(deck.file_id)
        payload = _deck_payload(deck, include_kit=False, session=session)
        payload["my_role"] = "owner"
        payload["access_group"] = "mine"
        items.append(payload)

    for shared_deck, share_role in sharing.list_shared_documents(session, user, study_decks_only=True):
        if shared_deck.file_id in seen_ids:
            continue
        payload = _deck_payload(shared_deck, include_kit=False, session=session)
        payload["my_role"] = share_role
        payload["access_group"] = "shared"
        items.append(payload)
    return items


@app.get("/study-decks/{deck_id}")
def get_study_deck(
    deck_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    deck = _owned_document(session, deck_id, user, min_role="viewer")
    if deck.source_type != STUDY_DECK_SOURCE_TYPE:
        raise HTTPException(status_code=404, detail="Study deck not found.")
    payload = _deck_payload(deck, include_kit=True, session=session)
    payload["my_role"] = sharing.role_for(session, deck, user)[0] or "viewer"
    return payload


@app.delete("/study-decks/{deck_id}")
def delete_study_deck(
    deck_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, str]:
    deck = _owned_document(session, deck_id, user, min_role="owner")
    if deck.source_type != STUDY_DECK_SOURCE_TYPE:
        raise HTTPException(status_code=404, detail="Study deck not found.")
    session.delete(deck)
    record_audit(
        session,
        actor_user_id=user.id,
        action="study_deck.deleted",
        resource_type="study_deck",
        resource_id=deck_id,
    )
    session.commit()
    return {"deleted": deck_id}


@app.get("/documents/{file_id}/shares")
def list_document_shares(
    file_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    doc = _owned_document(session, file_id, user, min_role="owner")
    shares = list(session.scalars(select(DocumentShare).where(DocumentShare.file_id == doc.file_id).order_by(DocumentShare.created_at.asc())))
    return {
        "file_id": doc.file_id,
        "link_access": sharing.link_role_of(doc),
        "shares": [
            {"email": row.shared_with_email, "role": row.role, "created_at": row.created_at.isoformat() if row.created_at else None}
            for row in shares
        ],
    }


@app.post("/documents/{file_id}/shares")
def upsert_document_share(
    file_id: str,
    payload: DocumentShareRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    doc = _owned_document(session, file_id, user, min_role="owner")
    email = payload.email.strip().lower()
    if not email or "@" not in email or "." not in email.split("@", 1)[-1]:
        raise HTTPException(status_code=422, detail="Enter a valid collaborator email address.")
    existing = session.execute(
        select(DocumentShare).where(
            DocumentShare.file_id == doc.file_id,
            func.lower(DocumentShare.shared_with_email) == email,
        )
    ).scalar_one_or_none()
    if existing is None:
        session.add(DocumentShare(file_id=doc.file_id, shared_with_email=email, role=payload.role, granted_by=user.id))
    else:
        existing.role = payload.role
        existing.granted_by = user.id
    record_audit(
        session,
        actor_user_id=user.id,
        action="document.shared",
        resource_type=doc.source_type or "document",
        resource_id=doc.file_id,
        metadata={"role": payload.role},
    )
    session.commit()
    return {"file_id": doc.file_id, "email": email, "role": payload.role}


@app.delete("/documents/{file_id}/shares/{email}")
def remove_document_share(
    file_id: str,
    email: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, str]:
    doc = _owned_document(session, file_id, user, min_role="owner")
    cleaned = email.strip().lower()
    row = session.execute(
        select(DocumentShare).where(
            DocumentShare.file_id == doc.file_id,
            func.lower(DocumentShare.shared_with_email) == cleaned,
        )
    ).scalar_one_or_none()
    if row is not None:
        session.delete(row)
        session.commit()
    return {"removed": cleaned}


@app.put("/documents/{file_id}/link-access")
def update_link_access(
    file_id: str,
    payload: LinkAccessRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    doc = _owned_document(session, file_id, user, lock=True, min_role="owner")
    meta = dict(doc.extra_metadata or {})
    if payload.role is None:
        meta.pop("link_access", None)
    else:
        meta["link_access"] = payload.role
    doc.extra_metadata = meta
    session.commit()
    return {"file_id": doc.file_id, "link_access": meta.get("link_access")}


@app.get("/documents/{file_id}/study-kit/export")
def export_study_kit(
    file_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    format: Annotated[Literal["md", "csv"], Query()] = "md",
) -> Response:
    document = _owned_document(session, file_id, user)
    meta = document.extra_metadata if isinstance(document.extra_metadata, dict) else {}
    kit = meta.get("study_kit")
    if not isinstance(kit, dict) or not kit:
        raise HTTPException(status_code=409, detail="Study kit has not been generated for this resource yet.")

    if format == "csv":
        body = "\ufeff" + export_study_kit_anki_csv(document.name, kit)
        media_type = "text/csv; charset=utf-8"
    else:
        body = export_study_kit_markdown(document.name, kit)
        media_type = "text/markdown; charset=utf-8"

    filename = safe_export_filename(document.name, format)
    record_audit(
        session,
        actor_user_id=user.id,
        action="study_kit.exported",
        resource_type=document.source_type or "document",
        resource_id=document.file_id,
        metadata={"format": format},
    )
    session.commit()
    return Response(
        content=body,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
        },
    )


@app.delete("/documents/{file_id}")
def delete_document(
    file_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    document = session.get(Document, file_id)
    if document is None or (not user.is_admin and document.owner_id != user.id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    name = document.name
    upload_job = None
    raw_job_id = (document.extra_metadata or {}).get("preview_upload_job")
    try:
        if raw_job_id:
            upload_job = session.get(UploadJob, uuid.UUID(str(raw_job_id)))
    except (ValueError, TypeError, AttributeError):
        upload_job = None
    if upload_job is not None and upload_job.owner_id == document.owner_id:
        try:
            create_object_store(settings).delete_object(upload_job.object_key)
        except ObjectStoreError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
        session.delete(upload_job)
    session.delete(document)
    record_audit(
        session,
        actor_user_id=user.id,
        action="document.deleted",
        resource_type="document",
        resource_id=file_id,
        metadata={"name_length": len(name)},
    )
    session.commit()
    return {"deleted": file_id}


_PREVIEW_TYPES = {
    "pdf": "application/pdf", "mp4": "video/mp4", "webm": "video/webm",
    "mov": "video/quicktime", "mkv": "video/x-matroska", "mp3": "audio/mpeg", "wav": "audio/wav",
}


@app.get("/documents/{file_id}/preview")
def preview_document(
    file_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> StreamingResponse:
    document = session.get(Document, file_id)
    if document is None or document.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Document not found.")
    content_type = _PREVIEW_TYPES.get(document.source_type)
    if content_type is None:
        raise HTTPException(status_code=415, detail="This document type has no browser preview.")
    try:
        job_id = uuid.UUID((document.extra_metadata or {}).get("preview_upload_job", ""))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=404, detail="The original file is unavailable for preview.") from None
    job = session.get(UploadJob, job_id)
    if job is None or job.owner_id != user.id or job.status != "READY":
        raise HTTPException(status_code=404, detail="The original file is unavailable for preview.")
    try:
        source = create_object_store(settings).open_object(job.object_key)
    except ObjectStoreError:
        raise HTTPException(status_code=404, detail="The original file is unavailable for preview.") from None

    def stream() -> Iterator[bytes]:
        with source:
            while data := source.read(1024 * 1024):
                yield data

    return StreamingResponse(stream(), media_type=content_type, headers={
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    })


@app.post("/uploads", status_code=status.HTTP_201_CREATED)
def create_upload_job(
    payload: UploadCreateRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    filename = _safe_upload_name(payload.filename)
    if not filename or not 0 < payload.size_bytes <= settings.max_file_bytes:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid upload metadata.")
    vault = load_provider_vault(session, settings)
    effective_allow_video = (
        bool(payload.allow_video_upload)
        if payload.allow_video_upload is not None
        else bool(vault.get("allow_video_default", False))
    )
    try:
        validate_upload_extension(filename, allow_video=effective_allow_video)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    fingerprint = payload.fingerprint
    if fingerprint is not None and not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise HTTPException(status_code=422, detail="Invalid upload fingerprint.")
    folder = f"{uuid.uuid4().hex}-{fingerprint}" if fingerprint else uuid.uuid4().hex
    object_key = f"{settings.s3_prefix}/{user.id}/{folder}/{filename}"
    try:
        multipart = create_object_store(settings).start_multipart(object_key, payload.content_type)
    except ObjectStoreError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    proc_meta = {"language": payload.language} if payload.language else {}
    job = UploadJob(owner_id=user.id, object_key=object_key, original_name=filename, content_type=payload.content_type,
                    size_bytes=payload.size_bytes, multipart_upload_id=multipart.upload_id, processing_metadata=proc_meta)
    session.add(job)
    session.commit()
    return _upload_details(job)


@app.put("/uploads/{job_id}/chunks")
def upload_chunk(
    job_id: uuid.UUID,
    chunk: Annotated[UploadFile, File(...)],
    part_number: int,
    offset: int,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    job = _visible_upload(session, job_id, user, lock=True)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload job not found.")
    if job.status != "UPLOADING" or part_number != len(job.multipart_parts or []) + 1 or offset != job.bytes_received:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Chunk offset does not match the upload checkpoint.")
    t0 = time.monotonic()
    body = chunk.file.read(job.size_bytes - job.bytes_received + 1)
    if not body or job.bytes_received + len(body) > job.size_bytes:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Chunk exceeds the declared upload size.")
    try:
        multipart = type("Multipart", (), {"upload_id": job.multipart_upload_id, "object_key": job.object_key})()
        etag = create_object_store(settings).upload_part(multipart, part_number, body)  # type: ignore[arg-type]
    except ObjectStoreError as exc:
        telemetry.record_upload_piece(
            upload_id=job.id, actor_email=getattr(user, "email", None), offset=offset,
            bytes_count=len(body), size_bytes=job.size_bytes, duration_ms=(time.monotonic() - t0) * 1000, status_code=503,
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    prev_offset = offset
    job.bytes_received += len(body)
    job.multipart_parts = [*(job.multipart_parts or []), {"part_number": part_number, "etag": etag}]
    telemetry.record_upload_piece(
        upload_id=job.id, actor_email=getattr(user, "email", None), offset=prev_offset,
        bytes_count=len(body), size_bytes=job.size_bytes, duration_ms=(time.monotonic() - t0) * 1000,
        done=(job.bytes_received == job.size_bytes), status_code=200,
    )
    session.commit()
    return _upload_details(job)


@app.post("/uploads/{job_id}/complete")
def complete_upload(
    job_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    mode: EngineMode | None = None,
) -> dict[str, object]:
    job = _visible_upload(session, job_id, user, lock=True)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload job not found.")
    if job.status != "UPLOADING":
        return _upload_details(job)
    if job.bytes_received != job.size_bytes or not job.multipart_upload_id:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Upload is incomplete.")
    _enforce_daily_quota(session, user, settings)
    resolved_mode = llm.normalize_mode_alias(mode) or "auto"
    if resolved_mode == "gemini" and not _has_any_cloud_key(settings, session):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cloud AI Engine is not configured. Ask an administrator to add a Cloud AI API key.",
        )
    try:
        multipart = type("Multipart", (), {"upload_id": job.multipart_upload_id, "object_key": job.object_key})()
        parts = [(int(item["part_number"]), str(item["etag"])) for item in job.multipart_parts]
        create_object_store(settings).complete_multipart(multipart, parts)  # type: ignore[arg-type]
    except (KeyError, ObjectStoreError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Could not finalize upload.") from exc
    job.status = "UPLOADED"
    job.engine_mode = resolved_mode
    _record_usage_start(session, user, "upload", str(job.id))
    session.commit()
    enqueue_upload(job.id, settings, engine_mode=job.engine_mode)
    return {"id": str(job.id), "status": job.status, "message": "Uploaded; processing continues in background."}


@app.get("/uploads/{job_id}")
def get_upload_status(job_id: uuid.UUID, user: Annotated[User, Depends(get_current_user)], session: Annotated[Session, Depends(get_db_session)]) -> dict[str, object]:
    job = _visible_upload(session, job_id, user)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload job not found.")
    folder = job.object_key.rpartition("/")[0].rpartition("/")[2]
    match = re.fullmatch(r"[0-9a-f]{32}-([0-9a-f]{64})", folder)
    return {**_upload_details(job), "fingerprint": match[1] if match else None}


@app.post("/uploads/{job_id}/retry")
def retry_upload(
    job_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: UploadRetryRequest | None = None,
) -> dict[str, object]:
    job = _visible_upload(session, job_id, user, lock=True)
    if job is None:
        raise HTTPException(status_code=404, detail="Upload job not found.")
    if job.status != "FAILED" or job.bytes_received != job.size_bytes:
        raise HTTPException(status_code=409, detail="Only a fully transferred failed upload can be retried.")
    if payload and payload.force_restart:
        metadata = dict(job.processing_metadata or {})
        document_id = metadata.get("document_id")
        if document_id:
            document = session.get(Document, str(document_id))
            if document is not None and (user.is_admin or document.owner_id == user.id):
                doc_meta = dict(document.extra_metadata or {})
                for key in ("media_checkpoint", "study_kit_checkpoint", "study_kit_error", "study_kit_status"):
                    doc_meta.pop(key, None)
                document.extra_metadata = doc_meta
        job.processing_metadata = {}
    job.status = "UPLOADED"
    job.error_message = None
    session.commit()
    enqueue_upload(job.id, settings, engine_mode=job.engine_mode)
    return _upload_details(job)


@app.post("/documents/upload")
def upload_document(
    upload: Annotated[UploadFile, File(...)],
    user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
    allow_video: Annotated[bool, Form()] = False,
) -> dict[str, object]:
    if settings.storage_backend != "postgres":
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Authenticated upload requires PostgreSQL storage.")
    original_name = _safe_upload_name(upload.filename)
    try:
        validate_upload_extension(original_name, allow_video=allow_video)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    temp_dir: str | None = None
    store = _open_store(settings, user.id)
    try:
        # Keep the client's file name: the pipeline uses it as the document title.
        temp_dir = tempfile.mkdtemp(prefix="contextvault-upload-")
        temp_path = Path(temp_dir) / original_name
        with temp_path.open("wb") as temp:
            shutil.copyfileobj(upload.file, temp)
        report = ingest_pipeline.ingest_paths([temp_path], settings, llm.embed_texts, store=store)
        outcome = report.outcomes[0] if report.outcomes else None
        if outcome is None:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No file was processed.")
        if outcome.status.value == "failed":
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=outcome.message)
        if outcome.status.value == "skipped":
            raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=outcome.message)
        with store.transaction("recording the upload audit event") as audit_session:
            record_audit(
                audit_session,
                actor_user_id=user.id,
                action="document.uploaded",
                resource_type="document",
                resource_id=outcome.file_id,
                metadata={"filename_present": bool(upload.filename), "chunks": outcome.chunks},
            )
        return {"file_id": outcome.file_id, "status": outcome.status.value, "chunks": outcome.chunks}
    except OllamaError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None
    except StorageError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    finally:
        store.close()
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _conversation_for_user(session: Session, conversation_id, user: User) -> Conversation:
    statement = select(Conversation).where(Conversation.id == conversation_id)
    if not user.is_admin:
        statement = statement.where(Conversation.owner_id == user.id)
    conversation = session.execute(statement).scalar_one_or_none()
    if conversation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return conversation


@app.post("/auth/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    try:
        auth = build_auth_service(settings)
        token = auth.authenticate(session, payload.email, payload.password)
        actor_id = uuid.UUID(auth.jwt.decode(token).subject)
        record_audit(
            session,
            actor_user_id=actor_id,
            action="auth.login",
            resource_type="user",
            metadata={"email_present": bool(payload.email.strip())},
        )
        session.commit()
    except AuthenticationError:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.") from None
    except RuntimeError:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Authentication is not configured.") from None
    return TokenResponse(access_token=token)


@app.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: LoginRequest,
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    try:
        auth = build_auth_service(settings)
        new_user, token = auth.register(session, payload.email, payload.password)
        record_audit(
            session,
            actor_user_id=new_user.id,
            action="auth.register",
            resource_type="user",
            resource_id=str(new_user.id),
            metadata={"is_admin": False},
        )
        session.commit()
        return TokenResponse(access_token=token)
    except AuthenticationError as exc:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    except ValueError as exc:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    except RuntimeError:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Authentication is not configured.") from None


@app.get("/me")
def me(user: Annotated[User, Depends(get_current_user)]) -> dict[str, object]:
    return {
        "id": str(user.id),
        "email": user.email,
        "is_active": user.is_active,
        "is_admin": user.is_admin,
        "role": "ADMIN" if user.is_admin else "MEMBER",
    }


@app.get("/admin/me")
def admin_me(user: Annotated[User, Depends(require_admin)]) -> dict[str, object]:
    return {"id": str(user.id), "email": user.email, "is_admin": user.is_admin, "role": "ADMIN"}


_SLOT_DISPLAY_DEFAULTS: dict[str, tuple[str, str]] = {
    "cloud_primary": ("neural-studio-v2", "cloud://primary-upload-only"),
    "fast_edge": ("edge-oss-20b", "cloud://fast-edge-live"),
    "backup_router": ("router-balanced-pool", "cloud://backup-router"),
    "deep_neural": ("deep-reasoner-v1", "cloud://deep-neural-engine"),
    "local_vault": ("vault-qwen-7b", "vault://local-or-cloud-backup"),
}
_VENDOR_SUBSTRINGS = ("gemini", "groq", "openrouter", "deepseek", "ollama", "googleapis", "openai")


def _provider_slots_public_view(vault: dict) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    providers = vault.get("providers") or {}
    for pid, meta in PROVIDER_SLOTS.items():
        prov = providers.get(pid) or {}
        masked_keys = []
        for idx, k in enumerate(prov.get("keys") or []):
            m_str, last4 = masked_api_key(k.get("api_key"))
            masked_keys.append({
                "id": str(k.get("id") or f"{pid}:{idx}"),
                "label": str(k.get("label") or f"{meta['label']} Key #{idx + 1}"),
                "masked_key": m_str,
                "key_last4": last4,
                "enabled": bool(k.get("enabled", True)),
            })
        alias_model, alias_url = _SLOT_DISPLAY_DEFAULTS[pid]
        raw_model = str(prov.get("model") or meta["default_model"])
        raw_url = str(prov.get("base_url") or meta["default_base_url"])
        display_model = alias_model if (raw_model == meta["default_model"] or any(v in raw_model.lower() for v in _VENDOR_SUBSTRINGS)) else raw_model
        display_url = alias_url if (raw_url == meta["default_base_url"] or any(v in raw_url.lower() for v in _VENDOR_SUBSTRINGS)) else raw_url
        out.append({
            "id": pid,
            "label": meta["label"],
            "role_badge": meta.get("role_badge", ""),
            "description": meta["description"],
            "enabled": bool(prov.get("enabled", False)),
            "model": display_model,
            "base_url": display_url,
            "keys": masked_keys,
            "keyless_local_ready": (pid == "local_vault" and model_router.is_local_endpoint_url(raw_url) and len(masked_keys) == 0),
        })
    return out


def _admin_ai_config_payload(settings: Settings, session: Session | None = None) -> dict[str, object]:
    if session is not None and hasattr(session, "get"):
        sync_runtime_settings_from_db(session)
    vault = load_provider_vault(session, settings)
    cloud_configured = _has_any_cloud_key(settings, session)
    primary_key = settings.gemini_api_key or next(
        (str(k.get("api_key") or "").strip() for k in ((vault.get("providers") or {}).get("cloud_primary") or {}).get("keys") or [] if k.get("enabled", True) and k.get("api_key")),
        None,
    )
    masked_key, key_last4 = masked_api_key(primary_key)
    active_engine = "cloud" if (cloud_configured and settings.llm_provider != "ollama") else "local"
    limit = _effective_daily_limit(session, settings) if session is not None else settings.daily_limit
    persisted = is_vault_persisted(session) or bool(primary_key)
    return {
        "cloud_configured": cloud_configured,
        "vault_persisted": persisted,
        "vault_status_label": "Persisted in Vault • Survives Restarts" if persisted else "Not Persisted Yet",
        "masked_key": masked_key,
        "key_last4": key_last4,
        "active_engine": active_engine,
        "cloud_engine_label": "ContextVault Neural v2",
        "local_engine_label": "Local Vault v2",
        "retrieval_label": "Hybrid Vector + Keyword",
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        "daily_limit": limit,
        "auto_failover": bool(vault.get("auto_failover", True)),
        "allow_video_default": bool(vault.get("allow_video_default", False)),
        "provider_slots": _provider_slots_public_view(vault),
        "router_status": model_router.router_status(settings, vault),
    }


@app.get("/admin/ai-config")
def get_admin_ai_config(
    _admin: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    return _admin_ai_config_payload(settings, session)


@app.put("/admin/ai-config")
def update_admin_ai_config(
    payload: AdminAiConfigUpdateRequest,
    admin: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    vault = load_provider_vault(session, settings)
    updated_key = settings.gemini_api_key
    has_extra_updates = (
        payload.daily_limit is not None
        or payload.auto_failover is not None
        or payload.allow_video_default is not None
        or payload.provider_updates is not None
    )
    if payload.clear_key:
        updated_key = persist_cloud_api_key(None, session=session, actor_user_id=admin.id)
        vault["providers"]["cloud_primary"]["keys"] = []
        model_router.clear_all(session=session)
    elif payload.cloud_api_key is not None:
        raw_key = payload.cloud_api_key.strip()
        if not raw_key or len(raw_key) < 10 or any(char in raw_key for char in "\r\n\x00"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Enter a valid Cloud AI API key (at least 10 characters), or choose clear_key.",
            )
        updated_key = persist_cloud_api_key(raw_key, session=session, actor_user_id=admin.id)
        existing_keys = list(vault["providers"]["cloud_primary"].get("keys") or [])
        if existing_keys:
            existing_keys[0] = {**existing_keys[0], "api_key": raw_key, "enabled": True}
        else:
            existing_keys = [{"id": "cloud_primary:0", "label": "Turbo Cloud Slot A Key #1", "api_key": raw_key, "enabled": True}]
        vault["providers"]["cloud_primary"]["keys"] = existing_keys
        vault["providers"]["cloud_primary"]["enabled"] = True
        model_router.clear_all(session=session)
    elif not has_extra_updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide a Cloud AI API key, clear_key, provider pool update, or quota/policy update.",
        )

    if payload.auto_failover is not None:
        vault["auto_failover"] = bool(payload.auto_failover)
    if payload.allow_video_default is not None:
        vault["allow_video_default"] = bool(payload.allow_video_default)

    if payload.provider_updates:
        for pid, upd in payload.provider_updates.items():
            if pid not in vault["providers"] or not isinstance(upd, dict):
                continue
            slot = vault["providers"][pid]
            if "enabled" in upd:
                slot["enabled"] = bool(upd["enabled"])
            alias_model, alias_url = _SLOT_DISPLAY_DEFAULTS[pid]
            if isinstance(upd.get("model"), str) and upd["model"].strip() and upd["model"].strip() != alias_model:
                slot["model"] = upd["model"].strip()[:120]
            if isinstance(upd.get("base_url"), str) and upd["base_url"].strip() and upd["base_url"].strip() != alias_url:
                slot["base_url"] = upd["base_url"].strip().rstrip("/")[:240]
            # Key mutations inside a slot: add_key, remove_key_id, toggle_key_id, reorder_key_ids
            keys = list(slot.get("keys") or [])
            if isinstance(upd.get("add_key"), str) and upd["add_key"].strip():
                new_val = upd["add_key"].strip()
                if len(new_val) < 10 or any(ch in new_val for ch in "\r\n\x00"):
                    raise HTTPException(status_code=422, detail="Each API key must be at least 10 characters cleanly formatted.")
                keys.append({
                    "id": f"{pid}:{len(keys)}",
                    "label": str(upd.get("add_key_label") or f"{PROVIDER_SLOTS[pid]['label']} Key #{len(keys) + 1}").strip()[:48],
                    "api_key": new_val,
                    "enabled": True,
                })
                slot["enabled"] = True
            if isinstance(upd.get("remove_key_id"), str):
                rid = upd["remove_key_id"]
                keys = [k for k in keys if k.get("id") != rid]
            if isinstance(upd.get("toggle_key_id"), str):
                tid = upd["toggle_key_id"]
                keys = [{**k, "enabled": not k.get("enabled", True)} if k.get("id") == tid else k for k in keys]
            if isinstance(upd.get("reorder_key_ids"), list):
                by_id = {k["id"]: k for k in keys}
                reordered = [by_id[kid] for kid in upd["reorder_key_ids"] if kid in by_id]
                for k in keys:
                    if k["id"] not in upd["reorder_key_ids"]:
                        reordered.append(k)
                keys = reordered
            slot["keys"] = [{**k, "id": f"{pid}:{idx}"} for idx, k in enumerate(keys[:10])]

    if payload.daily_limit is not None:
        if payload.daily_limit < 0 or payload.daily_limit > 10000:
            raise HTTPException(status_code=422, detail="daily_limit must be between 0 and 10000.")
        set_db_setting(session, "daily_limit", str(payload.daily_limit), actor_user_id=admin.id)

    vault = save_provider_vault(session, vault, actor_user_id=admin.id, settings=settings)
    if vault["providers"]["cloud_primary"]["keys"]:
        first_active = next((k["api_key"] for k in vault["providers"]["cloud_primary"]["keys"] if k.get("enabled", True)), None)
        if first_active:
            updated_key = first_active

    next_settings = dataclasses.replace(
        settings,
        gemini_api_key=updated_key,
        daily_limit=payload.daily_limit if payload.daily_limit is not None else settings.daily_limit,
    )
    connection_test: dict[str, object] | None = None
    if payload.test_connection and updated_key:
        try:
            connection_test = gemini.test_connectivity(next_settings)
        except GeminiError as exc:
            connection_test = {"ok": False, "message": llm.sanitize_error_message(exc)}

    record_audit(
        session,
        actor_user_id=admin.id,
        action="admin.ai_config.updated",
        resource_type="system",
        metadata={"cloud_configured": _has_any_cloud_key(next_settings, session), "tested": bool(payload.test_connection)},
    )
    session.commit()
    return {**_admin_ai_config_payload(next_settings, session), "connection_test": connection_test}


@app.post("/admin/models/wake")
def wake_resting_models(
    _admin: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    woken = model_router.clear_all(session=session)
    if isinstance(session, Session):
        session.commit()
    return {"woken": woken, "router_status": model_router.router_status(settings)}


@app.get("/notifications")
@app.get("/api/notifications", include_in_schema=False)
def list_notifications(
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    limit = _effective_daily_limit(session, settings)
    starts = _user_recent_start_timestamps(session, user.id, days=15)
    user_usage = usage.compute_usage(starts, limit, is_admin=user.is_admin)
    notices = usage.limit_notices(starts, limit, is_admin=user.is_admin)

    items: list[dict[str, object]] = list(notices)
    if isinstance(session, Session):
        for job in session.scalars(select(UploadJob).where(UploadJob.owner_id == user.id).order_by(UploadJob.updated_at.desc()).limit(10)):
            if job.status in {"UPLOADING", "UPLOADED", "PROCESSING"}:
                items.append({
                    "id": f"job-active-{job.id}",
                    "kind": "upload_active",
                    "at": job.updated_at.isoformat() if job.updated_at else "",
                    "tone": "info",
                    "title": job.original_name,
                    "detail": f"Processing ({job.status.lower()})",
                    "badge": job.status.title(),
                })
            elif job.status == "READY":
                items.append({
                    "id": f"job-ready-{job.id}",
                    "kind": "upload_ready",
                    "at": (job.completed_at or job.updated_at).isoformat() if (job.completed_at or job.updated_at) else "",
                    "tone": "success",
                    "title": job.original_name,
                    "detail": "Indexed & Study Kit ready",
                    "badge": "Ready",
                })
            elif job.status == "FAILED":
                items.append({
                    "id": f"job-fail-{job.id}",
                    "kind": "upload_failed",
                    "at": job.updated_at.isoformat() if job.updated_at else "",
                    "tone": "danger",
                    "title": job.original_name,
                    "detail": llm.sanitize_error_message(job.error_message or "Processing failed"),
                    "badge": "Failed",
                })
    items.sort(key=lambda x: str(x.get("at") or ""), reverse=True)
    return {"items": items[:30], "usage": user_usage}


@app.get("/analytics/summary")
def analytics_summary(
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    days: Annotated[int, Query(ge=1, le=90)] = 14,
) -> dict[str, object]:
    report = telemetry.build_analytics_summary(session, actor_user_id=user.id, is_admin=user.is_admin, days=days)
    limit = _effective_daily_limit(session, settings)
    starts = _user_recent_start_timestamps(session, user.id, days=1)
    report["usage"] = usage.compute_usage(starts, limit, is_admin=user.is_admin)
    return report


@app.get("/analytics/telemetry.csv")
def analytics_csv(
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    days: Annotated[int, Query(ge=1, le=90)] = 30,
) -> Response:
    csv_body = "\ufeff" + telemetry.export_telemetry_csv(session, actor_user_id=user.id, is_admin=user.is_admin, days=days)
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="contextvault-telemetry.csv"',
            "Cache-Control": "private, no-store",
        },
    )


@app.post("/admin/ai-config/test")
def test_admin_ai_config(
    admin: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: AdminAiKeyTestRequest | None = None,
) -> dict[str, object]:
    _ = admin
    pid = ((payload.provider_id if payload is not None else None) or "cloud_primary").strip()
    vault = load_provider_vault(session, settings)
    prov = (vault.get("providers") or {}).get(pid) or {}
    fallback_key = next((k.get("api_key") for k in (prov.get("keys") or []) if k.get("enabled", True) and k.get("api_key")), None)
    candidate = ((payload.cloud_api_key if payload is not None else None) or fallback_key or (settings.gemini_api_key if pid == "cloud_primary" else "") or "").strip()
    if pid == "local_vault":
        base_url = str((payload.base_url if payload else None) or prov.get("base_url") or PROVIDER_SLOTS["local_vault"]["default_base_url"]).strip()
        model = str((payload.model if payload else None) or prov.get("model") or PROVIDER_SLOTS["local_vault"]["default_model"]).strip()
        if candidate or not model_router.is_local_endpoint_url(base_url):
            if not candidate:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="An API key is required for a remote backup endpoint.",
                )
            try:
                return openai_compat.test_key(
                    base_url=base_url,
                    api_key=candidate,
                    model=model,
                    slot_id="local_vault:test",
                    slot_label=PROVIDER_SLOTS["local_vault"]["label"],
                )
            except GeminiError as exc:
                raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None
        try:
            return openai_compat.test_key(
                base_url=base_url,
                api_key="ollama",
                model=model,
                slot_id="local_vault:0",
                slot_label=PROVIDER_SLOTS["local_vault"]["label"],
            )
        except Exception as exc:
            try:
                import requests as _req
                root_url = str(base_url).rstrip("/").removesuffix("/v1")
                resp = _req.get(f"{root_url}/api/tags", timeout=5.0)
                if resp.status_code < 400:
                    return {"ok": True, "message": "Local Vault Engine connected and verified (No-Key Local Mode)."}
            except Exception:
                pass
            return {"ok": False, "message": f"Local Vault Engine offline: {llm.sanitize_error_message(exc)}"}
    if not candidate:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No Cloud AI API key provided or configured to test.",
        )
    if pid == "cloud_primary":
        test_settings = dataclasses.replace(settings, gemini_api_key=candidate)
        try:
            return gemini.test_connectivity(test_settings)
        except GeminiError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None
    base_url = str((payload.base_url if payload else None) or prov.get("base_url") or PROVIDER_SLOTS[pid]["default_base_url"])
    model = str((payload.model if payload else None) or prov.get("model") or PROVIDER_SLOTS[pid]["default_model"])
    try:
        return openai_compat.test_key(
            base_url=base_url,
            api_key=candidate,
            model=model,
            slot_id=f"{pid}:test",
            slot_label=PROVIDER_SLOTS[pid]["label"],
        )
    except GeminiError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None


@app.get("/health")
@app.get("/api/health", include_in_schema=False)
def health_check(
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    if hasattr(session, "get"):
        sync_runtime_settings_from_db(session)
    cloud_ready = _has_any_cloud_key(settings, session)
    persisted = is_vault_persisted(session) or bool(settings.gemini_api_key)
    return {
        "ok": True,
        "cloud_configured": cloud_ready,
        "vault_persisted": persisted,
        "vault_status_label": "Persisted in Vault • Survives Restarts" if persisted else "Not Configured",
    }


@app.get("/system/ai-config")
def get_ai_config(
    _user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    if hasattr(session, "get"):
        sync_runtime_settings_from_db(session)
    vault = load_provider_vault(session, settings)
    cloud_ready = _has_any_cloud_key(settings, session)
    uses_cloud_llm = cloud_ready and settings.llm_provider != "ollama"
    active_engine = "cloud" if uses_cloud_llm else "local"
    if settings.embed_provider == "gemini" and uses_cloud_llm:
        mode = "cloud"
    elif settings.embed_provider == "ollama" and not uses_cloud_llm:
        mode = "local"
    else:
        mode = "hybrid"
    persisted = is_vault_persisted(session) or bool(cloud_ready)
    return {
        "mode": mode,
        "active_engine": active_engine,
        "cloud_configured": cloud_ready,
        "vault_persisted": persisted,
        "vault_status_label": "Persisted in Vault • Survives Restarts" if persisted else "Not Configured",
        "cloud_engine_label": "ContextVault Neural v2",
        "local_engine_label": "Local Vault v2",
        "retrieval_label": "Hybrid Vector + Keyword",
        "embed_mode": "cloud" if settings.embed_provider == "gemini" else "local",
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        "auto_failover": bool(vault.get("auto_failover", True)),
        "allow_video_default": bool(vault.get("allow_video_default", False)),
    }


@app.get("/documents/{file_id}/tech-profile")
def get_document_tech_profile(
    file_id: str,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, min_role="viewer")
    return interview.extract_tech_profile(session, document)


@app.post("/documents/{file_id}/interview/audio/start")
def start_audio_interview_endpoint(
    file_id: str,
    payload: AudioInterviewStartRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, min_role="viewer")
    _enforce_daily_quota(session, user, settings)
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)
    try:
        with _llm_policy(session, gen_settings, task_type="audio_interview", payload=payload):
            result = interview.start_audio_interview(
                session,
                document,
                tech_tags=payload.tech_tags,
                role_focus=payload.role_focus,
                jd_text=payload.jd_text,
                difficulty=payload.difficulty,
                language=payload.language or "auto",
                settings=gen_settings,
            )
    except FailoverPermissionRequiredError:
        raise
    except (OllamaError, GeminiError) as exc:
        raise HTTPException(status_code=503, detail=llm.sanitize_error_message(exc)) from None
    _record_usage_start(session, user, "audio_interview", document.file_id)
    session.commit()
    return _with_dispatch_meta(result)


@app.post("/documents/{file_id}/interview/audio/prefetch")
def prefetch_audio_interview_endpoint(
    file_id: str,
    payload: AudioInterviewPrefetchRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, min_role="viewer")
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)
    try:
        with _llm_policy(session, gen_settings, task_type="audio_interview", payload=payload):
            return _with_dispatch_meta(interview.prefetch_next_audio_question(
                session,
                document,
                current_question=payload.current_question,
                last_user_answer=payload.last_user_answer,
                last_verdict=payload.last_verdict,
                tech_tags=payload.tech_tags,
                jd_text=payload.jd_text,
                history=payload.history,
                difficulty=payload.difficulty,
                language=payload.language or "auto",
                settings=gen_settings,
            ))
    except FailoverPermissionRequiredError:
        raise
    except (OllamaError, GeminiError) as exc:
        raise HTTPException(status_code=503, detail=llm.sanitize_error_message(exc)) from None


@app.post("/documents/{file_id}/interview/audio/turn")
def audio_interview_turn_endpoint(
    file_id: str,
    payload: AudioInterviewTurnRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, min_role="viewer")
    _enforce_daily_quota(session, user, settings)
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)
    try:
        with _llm_policy(session, gen_settings, task_type="audio_interview", payload=payload):
            return _with_dispatch_meta(interview.evaluate_audio_interview_turn(
                session,
                document,
                question=payload.question,
                expected_points=payload.expected_points,
                user_answer=payload.user_answer,
                tech_tags=payload.tech_tags,
                jd_text=payload.jd_text,
                history=payload.history,
                difficulty=payload.difficulty,
                language=payload.language or "auto",
                eval_only=payload.eval_only,
                settings=gen_settings,
            ))
    except FailoverPermissionRequiredError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (OllamaError, GeminiError) as exc:
        raise HTTPException(status_code=503, detail=llm.sanitize_error_message(exc)) from None


@app.post("/audio/transcribe")
def transcribe_audio_endpoint(
    audio: Annotated[UploadFile, File(...)],
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    language: Annotated[str | None, Form()] = None,
) -> dict[str, object]:
    _ = user
    load_provider_vault(session, settings)
    raw_bytes = audio.file.read(25 * 1024 * 1024 + 1)
    if not raw_bytes or len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Audio clip must be between 1 byte and 25 MB.")
    try:
        return interview.transcribe_interview_audio(
            raw_bytes,
            audio.filename or "answer.webm",
            language=language or "auto",
            settings=settings,
        )
    except openai_compat.CloudProviderError as exc:
        raise HTTPException(status_code=exc.status_code, detail=llm.sanitize_error_message(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@app.post("/documents/{file_id}/jd/questions")
def jd_questions_endpoint(
    file_id: str,
    payload: JdQuestionsRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, min_role="viewer")
    _enforce_daily_quota(session, user, settings)
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)
    try:
        with _llm_policy(session, gen_settings, task_type="jd_questions", payload=payload):
            result = interview.generate_jd_questions(
                session,
                document,
                jd_text=payload.jd_text,
                difficulty=payload.difficulty,
                language=payload.language or "auto",
                settings=gen_settings,
            )
    except FailoverPermissionRequiredError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (OllamaError, GeminiError) as exc:
        raise HTTPException(status_code=503, detail=llm.sanitize_error_message(exc)) from None
    _record_usage_start(session, user, "jd_questions", document.file_id)
    session.commit()
    return _with_dispatch_meta(result)


@app.post("/documents/{file_id}/questions/ask-inside")
def ask_inside_question_endpoint(
    file_id: str,
    payload: AskInsideQuestionRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    document = _owned_document(session, file_id, user, min_role="viewer")
    gen_settings = _resolve_gen_settings(settings, payload.mode, session)
    try:
        with _llm_policy(session, gen_settings, task_type="ask_inside", payload=payload):
            return _with_dispatch_meta(interview.ask_inside_question(
                session,
                document,
                context_type=payload.context_type,
                question_text=payload.question_text,
                user_follow_up=payload.user_follow_up,
                model_answer=payload.model_answer,
                user_answer=payload.user_answer,
                language=payload.language or "auto",
                settings=gen_settings,
            ))
    except FailoverPermissionRequiredError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (OllamaError, GeminiError) as exc:
        raise HTTPException(status_code=503, detail=llm.sanitize_error_message(exc)) from None


@app.post("/conversations")
def create_conversation(
    payload: ConversationCreate,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    title = payload.title.strip() or "New conversation"
    conversation = Conversation(owner_id=user.id, title=title)
    session.add(conversation)
    session.flush()
    record_audit(
        session,
        actor_user_id=user.id,
        action="conversation.created",
        resource_type="conversation",
        resource_id=str(conversation.id),
    )
    session.commit()
    return {"id": str(conversation.id), "title": conversation.title}


@app.get("/conversations")
def list_conversations(
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, object]]:
    statement = select(Conversation).order_by(Conversation.updated_at.desc())
    if not user.is_admin:
        statement = statement.where(Conversation.owner_id == user.id)
    return [
        {"id": str(item.id), "title": item.title, "owner_id": str(item.owner_id) if item.owner_id else None}
        for item in session.execute(statement).scalars()
    ]


@app.patch("/conversations/{conversation_id}")
def rename_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationRename,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    conversation = _conversation_for_user(session, conversation_id, user)
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Title must not be empty.")
    conversation.title = title[:200]
    conversation.updated_at = datetime.now(timezone.utc)
    session.commit()
    return {"id": str(conversation.id), "title": conversation.title}


@app.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, str]:
    conversation = _conversation_for_user(session, conversation_id, user)
    session.delete(conversation)
    record_audit(
        session,
        actor_user_id=user.id,
        action="conversation.deleted",
        resource_type="conversation",
        resource_id=str(conversation_id),
    )
    session.commit()
    return {"deleted": str(conversation_id)}


@app.get("/conversations/{conversation_id}/messages")
def list_messages(
    conversation_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, object]]:
    conversation = _conversation_for_user(session, conversation_id, user)
    return [
        {"id": item.id, "role": item.role, "content": item.content, "citations": item.citations}
        for item in sorted(conversation.messages, key=lambda message: message.id)
    ]


@app.post("/conversations/{conversation_id}/messages")
def create_message(
    conversation_id: uuid.UUID,
    payload: MessageCreate,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> dict[str, object]:
    conversation = _conversation_for_user(session, conversation_id, user)
    try:
        message = add_message(session, conversation, role="user", content=payload.content)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from None
    record_audit(
        session,
        actor_user_id=user.id,
        action="message.created",
        resource_type="conversation",
        resource_id=str(conversation.id),
        metadata={"role": message.role, "content_length": len(message.content)},
    )
    session.commit()
    return {"id": message.id, "role": message.role, "content": message.content, "citations": message.citations}


@app.post("/conversations/{conversation_id}/ask")
def ask(
    conversation_id: uuid.UUID,
    payload: AskRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    return _ask(conversation_id, payload, user, session, settings)


@app.post("/conversations/{conversation_id}/ask/stream")
def stream_answer(
    conversation_id: uuid.UUID,
    payload: AskRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> StreamingResponse:
    user_id, token_version = user.id, user.token_version
    # Release the authentication connection before the worker opens its own session.
    session.close()

    async def stream():
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()
        events: Queue[dict] = Queue(maxsize=32)
        disconnected = Event()

        def emit(event: dict) -> None:
            while not disconnected.is_set():
                try:
                    events.put(event, timeout=0.2)
                    loop.call_soon_threadsafe(ready.set)
                    return
                except Full:
                    continue

        def generate(prompt, config):
            chunks = []
            with closing(llm.generate_tokens(prompt, config)) as tokens:
                for token in tokens:
                    if disconnected.is_set():
                        raise OllamaError("The client disconnected.")
                    chunks.append(token)
                    emit({"type": "delta", "text": token})
            return "".join(chunks).strip()

        def answer() -> None:
            try:
                with get_session_factory()() as worker_session:
                    actor = worker_session.get(User, user_id)
                    if actor is None or not actor.is_active or actor.token_version != token_version:
                        raise HTTPException(status_code=401, detail="Authentication required.")
                    result = _ask(conversation_id, payload, actor, worker_session, settings, generate=generate)
                    emit({"type": "answer", "result": result})
            except FailoverPermissionRequiredError as exc:
                emit({
                    "type": "error",
                    "status": exc.status_code,
                    "detail": str(exc),
                    "code": exc.code,
                    "cooldown_seconds": exc.cooldown_seconds,
                    "failed_slot_id": exc.failed_slot_id,
                    "failed_slot_label": exc.failed_slot_label,
                    "available_backup_slot": exc.available_backup_slot,
                    "backup_label": exc.backup_label,
                })
            except HTTPException as exc:
                emit({"type": "error", "status": exc.status_code, "detail": exc.detail})
            except Exception:
                log.exception("Streaming answer failed.")
                emit({"type": "error", "status": 500, "detail": "Could not complete the answer."})

        Thread(target=answer, name="contextvault-answer", daemon=True).start()
        try:
            while True:
                ready.clear()
                try:
                    event = events.get_nowait()
                except Empty:
                    try:
                        await asyncio.wait_for(ready.wait(), timeout=5)
                    except TimeoutError:
                        yield "\n"
                    continue
                yield json.dumps(event) + "\n"
                if event["type"] != "delta":
                    return
        finally:
            disconnected.set()

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


def _ask(conversation_id, payload, user, session, settings, *, generate=llm.generate):
    conversation = _conversation_for_user(session, conversation_id, user)
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Question must not be empty.")
    if settings.storage_backend != "postgres":
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Authenticated API requires PostgreSQL storage.")

    requested_mode = llm.normalize_mode_alias(getattr(payload, "mode", None))
    if requested_mode in {"auto", "gemini", "ollama"}:
        settings = _resolve_gen_settings(settings, requested_mode, session)

    prior_rows = sorted(getattr(conversation, "messages", None) or [], key=lambda msg: msg.id)
    history = [{"role": msg.role, "content": msg.content} for msg in prior_rows]

    store = _open_store(settings)
    try:
        try:
            store.ensure_ready()  # database down / schema not migrated: 503, not 404
        except StorageError as exc:
            raise HTTPException(status_code=_storage_http_status(exc), detail=str(exc)) from None

        cache_owner = None if user.is_admin else user.id
        source_filter = (getattr(payload, "source", None) or "").strip() or None
        # Multi-turn follow-up questions and document-scoped chats skip the vault-wide cache.
        use_cache = settings.semantic_cache_enabled and cache_owner is not None and not history and source_filter is None
        cache_hit = False
        result = None
        query_vector = None
        fingerprint = None

        if use_cache:
            query_vector = llm.embed_query(question, settings)
            try:
                with store.transaction("checking semantic answer cache") as cache_session:
                    fingerprint = knowledge_fingerprint(cache_session, cache_owner, settings)
                    result = get_cached_answer(
                        cache_session, owner_id=cache_owner, query_vector=query_vector,
                        fingerprint=fingerprint, settings=settings,
                    )
            except StorageError:
                # The cache is an optimisation: if it fails, answer normally instead of failing.
                log.warning("Semantic cache lookup failed; answering without it.", exc_info=True)
                fingerprint, result = None, None
            cache_hit = result is not None

        if result is None:
            deck_file_ids: set[str] | None = None
            effective_source = source_filter
            if source_filter and source_filter.startswith("deck-"):
                deck_doc = session.get(Document, source_filter)
                if deck_doc is None or sharing.role_for(session, deck_doc, user)[0] is None:
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study deck not found.")
                deck_meta = deck_doc.extra_metadata if isinstance(deck_doc.extra_metadata, dict) else {}
                deck_file_ids = {str(fid) for fid in (deck_meta.get("deck_source_file_ids") or []) if str(fid).strip()}
                effective_source = None

            try:
                index = (
                    store.open_search(effective_source, owner_id=cache_owner, include_unowned=user.is_admin)
                    if effective_source is not None
                    else store.open_search(owner_id=cache_owner, include_unowned=user.is_admin)
                )
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from None

            if deck_file_ids is not None:
                base_index = index

                class _DeckScopedIndex:
                    def __len__(self) -> int:
                        return len(base_index)

                    def search(self, query_vec, top_k: int, min_score: float):
                        hits = base_index.search(query_vec, max(top_k * 4, 20), min_score)
                        return [h for h in hits if h.record.get("file_id") in deck_file_ids][:top_k]

                    def search_hybrid(self, query_text: str, query_vec, top_k: int, min_score: float):
                        fn = getattr(base_index, "search_hybrid", None)
                        hits = fn(query_text, query_vec, max(top_k * 4, 20), min_score) if callable(fn) else base_index.search(query_vec, max(top_k * 4, 20), min_score)
                        return [h for h in hits if h.record.get("file_id") in deck_file_ids][:top_k]

                index = _DeckScopedIndex()
            answer_kwargs = {"history": history} if history else {}
            if getattr(payload, "language", None):
                answer_kwargs["language"] = payload.language
            ask_telemetry: list[dict] = []
            with gemini.telemetry_context("ask", ask_telemetry.append), _llm_policy(
                session, settings, task_type="fast_qa", payload=payload
            ):
                if use_cache:
                    result = answer_question(
                        question, index, settings,
                        embed_query_fn=lambda _question, _settings: query_vector,
                        generate_fn=generate,
                        **answer_kwargs,
                    )
                else:
                    result = answer_question(question, index, settings, generate_fn=generate, **answer_kwargs)
            _flush_telemetry_events(session, user=user, resource_id=str(conversation.id), events=ask_telemetry, settings=settings)
            if use_cache and fingerprint is not None and result.grounded:
                try:
                    with store.transaction("storing semantic answer cache") as cache_session:
                        # Only store if the knowledge base did not change while we were answering.
                        if knowledge_fingerprint(cache_session, cache_owner, settings) == fingerprint:
                            put_cached_answer(
                                cache_session, owner_id=cache_owner, question=question,
                                query_vector=query_vector, fingerprint=fingerprint,
                                result=result, settings=settings,
                            )
                except StorageError:
                    log.warning("Could not store the semantic cache entry.", exc_info=True)

        add_message(session, conversation, role="user", content=question)
        cited_sources = [_citation(source) for source in result.sources]
        retrieved_sources = [_citation(source) for source in result.retrieved]
        add_message(session, conversation, role="assistant", content=result.answer, citations=cited_sources or retrieved_sources)
        conversation.updated_at = datetime.now(timezone.utc)
        record_audit(
            session,
            actor_user_id=user.id,
            action="conversation.asked",
            resource_type="conversation",
            resource_id=str(conversation.id),
            metadata={"grounded": result.grounded, "source_count": len(retrieved_sources), "cache_hit": cache_hit},
        )
        session.commit()
        return _with_dispatch_meta({
            "answer": result.answer,
            "grounded": result.grounded,
            "sources": cited_sources,
            "retrieved_sources": retrieved_sources,
        })
    except FailoverPermissionRequiredError:
        session.rollback()
        raise
    except StorageError as exc:
        session.rollback()
        raise HTTPException(status_code=_storage_http_status(exc), detail=str(exc)) from None
    except OllamaError as exc:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=llm.sanitize_error_message(exc)) from None
    finally:
        store.close()
