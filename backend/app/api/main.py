"""Minimal FastAPI application for authenticated API smoke tests and adapters."""
from __future__ import annotations

from typing import Annotated
import uuid

from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select

from app.api.auth import get_current_user, get_db_session, require_admin
from app.auth.security import AuthenticationError, JWTCodec
from app.auth.service import AuthService
from app.core.config import Settings, get_settings
from app.db.models import User
from app.db.models import Conversation
from app.services.answering import answer_question
from app.services.history import add_message, record_audit
from app.storage.factory import get_store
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
        index = store.open_search(owner_id=user.id if not user.is_admin else None, include_unowned=user.is_admin)
        result = answer_question(question, index, settings)
        add_message(session, conversation, role="user", content=question)
        citations = [
            {"ref": source.ref, "title": source.title, "file_id": source.file_id, "score": source.score}
            for source in result.sources
        ]
        add_message(session, conversation, role="assistant", content=result.answer, citations=citations)
        record_audit(
            session,
            actor_user_id=user.id,
            action="conversation.asked",
            resource_type="conversation",
            resource_id=str(conversation.id),
            metadata={"grounded": result.grounded, "source_count": len(result.sources)},
        )
        session.commit()
        return {"answer": result.answer, "grounded": result.grounded, "sources": citations}
    finally:
        store.close()
