"""Granular per-document and per-subject-deck sharing RBAC (owner / editor / viewer / link-share).

Adapted from ScriptForge Studio's `server/access.js`.
"""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentShare, User

ROLE_RANK = {"viewer": 1, "editor": 2, "owner": 3, "admin": 4}
SHARE_ROLES = ("viewer", "editor")


def link_role_of(doc: Document) -> str | None:
    meta = getattr(doc, "extra_metadata", None)
    if not isinstance(meta, dict):
        return None
    raw = str(meta.get("link_access") or "").strip().lower()
    return raw if raw in SHARE_ROLES else None


def role_for(session: Session, doc: Document | None, user: User) -> tuple[str | None, bool]:
    """Return `(role, via_link)` for `user` on `doc`, or `(None, False)` when private."""
    if doc is None:
        return None, False
    if getattr(doc, "owner_id", None) == user.id:
        return "owner", False
    if getattr(user, "is_admin", False):
        return "admin", False

    email = (getattr(user, "email", None) or "").strip().lower()
    explicit_role: str | None = None
    if email and hasattr(session, "execute"):
        try:
            row = session.execute(
                select(DocumentShare).where(
                    DocumentShare.file_id == doc.file_id,
                    func.lower(DocumentShare.shared_with_email) == email,
                )
            ).scalar_one_or_none()
            if row is not None and row.role in SHARE_ROLES:
                explicit_role = row.role
        except Exception:
            explicit_role = None

    link_role = link_role_of(doc)
    if explicit_role and (not link_role or ROLE_RANK[explicit_role] >= ROLE_RANK[link_role]):
        return explicit_role, False
    if link_role:
        via_link = not explicit_role or ROLE_RANK[link_role] > ROLE_RANK[explicit_role]
        return link_role, via_link
    return None, False


def has_min_role(role: str | None, min_role: str) -> bool:
    return role is not None and ROLE_RANK.get(role, 0) >= ROLE_RANK.get(min_role, 99)


def list_shared_documents(session: Session, user: User, *, study_decks_only: bool = False) -> list[tuple[Document, str]]:
    """Return `[(Document, role)]` explicitly shared with `user.email` (excluding docs they own)."""
    email = (getattr(user, "email", None) or "").strip().lower()
    if not email or not hasattr(session, "scalars"):
        return []
    try:
        shares = list(
            session.scalars(
                select(DocumentShare).where(func.lower(DocumentShare.shared_with_email) == email)
            )
        )
    except Exception:
        return []
    if not shares:
        return []
    role_by_fid = {s.file_id: s.role for s in shares if s.role in SHARE_ROLES}
    docs = list(session.scalars(select(Document).where(Document.file_id.in_(list(role_by_fid.keys())))))
    out: list[tuple[Document, str]] = []
    for doc in docs:
        if doc.owner_id == user.id:
            continue
        is_deck = getattr(doc, "source_type", None) == "study_deck"
        if study_decks_only and not is_deck:
            continue
        if not study_decks_only and is_deck:
            continue
        out.append((doc, role_by_fid.get(doc.file_id, "viewer")))
    return out
