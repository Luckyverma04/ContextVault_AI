"""Minimal FastAPI application for authenticated API smoke tests and adapters."""
from __future__ import annotations

from typing import Annotated
import uuid
from pathlib import Path
import tempfile
import shutil

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi import UploadFile, File
from pydantic import BaseModel
from sqlalchemy import select

from app.api.auth import get_current_user, get_db_session, require_admin
from app.auth.security import AuthenticationError, JWTCodec
from app.auth.service import AuthService
from app.core.config import Settings, get_settings
from app.db.models import User, UploadJob
from app.db.models import Conversation
from app.services.answering import answer_question
from app.services.history import add_message, record_audit
from app.services.semantic_cache import get_cached_answer, knowledge_fingerprint, put_cached_answer
from app.services import ollama
from app.ingestion import pipeline as ingest_pipeline
from app.storage.factory import get_store
from app.storage.base import StorageError
from app.storage.postgres_store import PostgresStore
from app.services.ollama import OllamaError
from app.services.upload_jobs import enqueue_upload
from app.storage.object_store import ObjectStoreError, create_object_store
from sqlalchemy.orm import Session

app = FastAPI(title="ContextVault AI API")


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ConversationCreate(BaseModel):
    title: str = "New conversation"


class MessageCreate(BaseModel):
    content: str


class AskRequest(BaseModel):
    question: str


class UploadCreateRequest(BaseModel):
    filename: str
    size_bytes: int
    content_type: str | None = None


def _visible_upload(session: Session, job_id: uuid.UUID, user: User) -> UploadJob | None:
    statement = select(UploadJob).where(UploadJob.id == job_id)
    if not user.is_admin:
        statement = statement.where(UploadJob.owner_id == user.id)
    return session.execute(statement).scalar_one_or_none()


@app.post("/uploads", status_code=status.HTTP_201_CREATED)
def create_upload_job(
    payload: UploadCreateRequest,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    filename = Path(payload.filename).name.strip()
    if not filename or payload.size_bytes < 0 or payload.size_bytes > settings.max_file_bytes:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid upload metadata.")
    object_key = f"{settings.s3_prefix}/{user.id}/{uuid.uuid4().hex}/{filename}"
    try:
        multipart = create_object_store(settings).start_multipart(object_key, payload.content_type)
    except ObjectStoreError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    job = UploadJob(owner_id=user.id, object_key=object_key, original_name=filename, content_type=payload.content_type,
                    size_bytes=payload.size_bytes, multipart_upload_id=multipart.upload_id)
    session.add(job)
    session.commit()
    return {"id": str(job.id), "status": job.status, "bytes_received": job.bytes_received, "size_bytes": job.size_bytes}


@app.put("/uploads/{job_id}/chunks")
async def upload_chunk(
    job_id: uuid.UUID,
    chunk: Annotated[UploadFile, File(...)],
    part_number: int,
    offset: int,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    job = _visible_upload(session, job_id, user)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload job not found.")
    if job.status != "UPLOADING" or part_number < 1 or offset != job.bytes_received:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Chunk offset does not match the upload checkpoint.")
    body = await chunk.read()
    if not body or job.bytes_received + len(body) > job.size_bytes:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Chunk exceeds the declared upload size.")
    try:
        multipart = type("Multipart", (), {"upload_id": job.multipart_upload_id, "object_key": job.object_key})()
        etag = create_object_store(settings).upload_part(multipart, part_number, body)  # type: ignore[arg-type]
    except ObjectStoreError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    job.bytes_received += len(body)
    job.multipart_parts = [*(job.multipart_parts or []), {"part_number": part_number, "etag": etag}]
    session.commit()
    return {"id": str(job.id), "status": job.status, "bytes_received": job.bytes_received, "size_bytes": job.size_bytes}


@app.post("/uploads/{job_id}/complete")
def complete_upload(
    job_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    job = _visible_upload(session, job_id, user)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload job not found.")
    if job.bytes_received != job.size_bytes or not job.multipart_upload_id:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Upload is incomplete.")
    try:
        multipart = type("Multipart", (), {"upload_id": job.multipart_upload_id, "object_key": job.object_key})()
        parts = [(int(item["part_number"]), str(item["etag"])) for item in job.multipart_parts]
        create_object_store(settings).complete_multipart(multipart, parts)  # type: ignore[arg-type]
    except (KeyError, ObjectStoreError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Could not finalize upload.") from exc
    job.status = "UPLOADED"
    session.commit()
    enqueue_upload(job.id, settings)
    return {"id": str(job.id), "status": job.status, "message": "Uploaded; processing continues in background."}


@app.get("/uploads/{job_id}")
def get_upload_status(job_id: uuid.UUID, user: Annotated[User, Depends(get_current_user)], session: Annotated[Session, Depends(get_db_session)]) -> dict[str, object]:
    job = _visible_upload(session, job_id, user)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload job not found.")
    return {"id": str(job.id), "status": job.status, "bytes_received": job.bytes_received, "size_bytes": job.size_bytes, "error_message": job.error_message}


@app.post("/documents/upload")
def upload_document(
    upload: Annotated[UploadFile, File(...)],
    user: Annotated[User, Depends(get_current_user)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, object]:
    if settings.storage_backend != "postgres":
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Authenticated upload requires PostgreSQL storage.")
    suffix = Path(upload.filename or "upload.bin").suffix
    temp_path: str | None = None
    store = PostgresStore(settings, owner_id=user.id)
    try:
        with tempfile.NamedTemporaryFile(prefix="contextvault-upload-", suffix=suffix, delete=False) as temp:
            temp_path = temp.name
            shutil.copyfileobj(upload.file, temp)
        report = ingest_pipeline.ingest_paths([Path(temp_path)], settings, ollama.embed_texts, store=store)
        outcome = report.outcomes[0] if report.outcomes else None
        if outcome is None:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No file was processed.")
        if outcome.status.value == "failed":
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=outcome.message)
        if outcome.status.value == "skipped":
            raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=outcome.message)
        with store._factory() as audit_session:
            record_audit(
                audit_session,
                actor_user_id=user.id,
                action="document.uploaded",
                resource_type="document",
                resource_id=outcome.file_id,
                metadata={"filename_present": bool(upload.filename), "chunks": outcome.chunks},
            )
            audit_session.commit()
        return {"file_id": outcome.file_id, "status": outcome.status.value, "chunks": outcome.chunks}
    except OllamaError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    except StorageError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    finally:
        store.close()
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def _conversation_for_user(session: Session, conversation_id, user: User) -> Conversation:
    statement = select(Conversation).where(Conversation.id == conversation_id)
    if not user.is_admin:
        statement = statement.where(Conversation.owner_id == user.id)
    conversation = session.execute(statement).scalar_one_or_none()
    if conversation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return conversation


def _service(settings: Settings) -> AuthService:
    if not settings.auth_jwt_secret:
        raise RuntimeError("AUTH_JWT_SECRET must be configured for login.")
    return AuthService(
        JWTCodec(settings.auth_jwt_secret, ttl_seconds=settings.auth_access_ttl_seconds),
        max_failures=settings.auth_max_login_failures,
        lock_seconds=settings.auth_lock_seconds,
    )


@app.post("/auth/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    try:
        auth = _service(settings)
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


@app.get("/me")
def me(user: Annotated[User, Depends(get_current_user)]) -> dict[str, object]:
    return {"id": str(user.id), "email": user.email, "is_active": user.is_active, "is_admin": user.is_admin}


@app.get("/admin/me")
def admin_me(user: Annotated[User, Depends(require_admin)]) -> dict[str, object]:
    return {"id": str(user.id), "email": user.email, "is_admin": user.is_admin}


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


@app.get("/conversations/{conversation_id}/messages")
def list_messages(
    conversation_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, object]]:
    conversation = _conversation_for_user(session, conversation_id, user)
    return [
        {"id": item.id, "role": item.role, "content": item.content, "citations": item.citations}
        for item in conversation.messages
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
    conversation = _conversation_for_user(session, conversation_id, user)
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Question must not be empty.")
    if settings.storage_backend != "postgres":
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Authenticated API requires PostgreSQL storage.")

    store = get_store(settings)
    try:
        cache_owner = None if user.is_admin else user.id
        cache_hit = False
        if settings.semantic_cache_enabled and cache_owner is not None:
            query_vector = ollama.embed_query(question, settings)
            with store._db("checking semantic answer cache") as cache_session:
                fingerprint = knowledge_fingerprint(cache_session, cache_owner, settings)
                result = get_cached_answer(
                    cache_session, owner_id=cache_owner, query_vector=query_vector,
                    fingerprint=fingerprint, settings=settings,
                )
                if result is not None and knowledge_fingerprint(cache_session, cache_owner, settings) != fingerprint:
                    result = None
            cache_hit = result is not None
            if result is None:
                index = store.open_search(owner_id=cache_owner)
                result = answer_question(
                    question, index, settings,
                    embed_query_fn=lambda _question, _settings: query_vector,
                )
                if result.grounded:
                    with store._db("storing semantic answer cache") as cache_session:
                        if knowledge_fingerprint(cache_session, cache_owner, settings) == fingerprint:
                            put_cached_answer(
                                cache_session, owner_id=cache_owner, question=question,
                                query_vector=query_vector, fingerprint=fingerprint,
                                result=result, settings=settings,
                            )
        else:
            index = store.open_search(owner_id=cache_owner, include_unowned=user.is_admin)
            result = answer_question(question, index, settings)
        add_message(session, conversation, role="user", content=question)
        cited_sources = [
            {"ref": source.ref, "title": source.title, "file_id": source.file_id, "score": source.score}
            for source in result.sources
        ]
        retrieved_sources = [
            {"ref": source.ref, "title": source.title, "file_id": source.file_id, "score": source.score}
            for source in result.retrieved
        ]
        add_message(session, conversation, role="assistant", content=result.answer, citations=cited_sources or retrieved_sources)
        record_audit(
            session,
            actor_user_id=user.id,
            action="conversation.asked",
            resource_type="conversation",
            resource_id=str(conversation.id),
            metadata={"grounded": result.grounded, "source_count": len(retrieved_sources), "cache_hit": cache_hit},
        )
        session.commit()
        return {
            "answer": result.answer,
            "grounded": result.grounded,
            "sources": cited_sources,
            "retrieved_sources": retrieved_sources,
        }
    except StorageError as exc:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from None
    except OllamaError as exc:
        session.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    finally:
        store.close()
