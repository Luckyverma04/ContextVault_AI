"""Persistence helpers for conversation history and privacy-safe activity footprints."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional
import uuid

from sqlalchemy.orm import Session

from app.db.models import AuditEvent, Conversation, Message

_SENSITIVE_KEYS = {"password", "password_hash", "token", "access_token", "refresh_token", "secret", "database_url"}


def safe_metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep audit metadata structured while dropping credential-like fields."""
    if not value:
        return {}
    return {str(key): item for key, item in value.items() if str(key).lower() not in _SENSITIVE_KEYS}


def record_audit(
    session: Session,
    *,
    actor_user_id: Optional[uuid.UUID],
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    metadata: Mapping[str, Any] | None = None,
    request_id: Optional[str] = None,
) -> AuditEvent:
    event = AuditEvent(
        actor_user_id=actor_user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details=safe_metadata(metadata),
        request_id=request_id,
    )
    session.add(event)
    return event


def add_message(session: Session, conversation: Conversation, *, role: str, content: str, citations=None) -> Message:
    if role not in {"user", "assistant", "system"}:
        raise ValueError("Message role must be user, assistant, or system.")
    if not content.strip():
        raise ValueError("Message content must not be empty.")
    message = Message(conversation=conversation, role=role, content=content, citations=list(citations or []))
    session.add(message)
    return message
