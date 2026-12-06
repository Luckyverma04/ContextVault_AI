"""FastAPI dependencies for bearer-token authentication.

The dependency validates the signed token and then re-reads the user from the database, so
disabled users and token-version revocations take effect immediately.  It does not put database
owner credentials or an application-wide user identity into process-global state.
"""
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.auth.security import AuthenticationError, JWTCodec
from app.auth.service import AuthService
from app.core.config import Settings, get_settings
from app.db.models import User
from app.db.session import get_session_factory

bearer_scheme = HTTPBearer(auto_error=False)


def get_db_session() -> Iterator[Session]:
    """Yield one request-scoped database session and always close it."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@lru_cache(maxsize=8)
def _build_auth_service(secret: str, ttl_seconds: int, max_failures: int, lock_seconds: int) -> AuthService:
    return AuthService(JWTCodec(secret, ttl_seconds=ttl_seconds), max_failures=max_failures, lock_seconds=lock_seconds)


def build_auth_service(settings: Settings) -> AuthService:
    """Return a shared AuthService for these settings (it holds no per-request state)."""
    if not settings.auth_jwt_secret:
        raise RuntimeError("AUTH_JWT_SECRET must be configured for authenticated API requests.")
    return _build_auth_service(
        settings.auth_jwt_secret,
        settings.auth_access_ttl_seconds,
        settings.auth_max_login_failures,
        settings.auth_lock_seconds,
    )


_auth_service = build_auth_service  # backwards-compatible name


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(bearer_scheme)],
    session: Annotated[Session, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> User:
    """Resolve an active user from an ``Authorization: Bearer`` header."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()
    try:
        return _auth_service(settings).current_user(session, credentials.credentials)
    except (AuthenticationError, ValueError, RuntimeError):
        raise _unauthorized() from None


def require_admin(user: Annotated[User, Depends(get_current_user)]) -> User:
    """Require an active authenticated administrator for an endpoint."""
    if not user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator access required.")
    return user
