"""Minimal FastAPI application for authenticated API smoke tests and adapters."""
from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel

from app.api.auth import get_current_user, get_db_session, require_admin
from app.auth.security import AuthenticationError, JWTCodec
from app.auth.service import AuthService
from app.core.config import Settings, get_settings
from app.db.models import User
from sqlalchemy.orm import Session

app = FastAPI(title="ContextVault AI API")


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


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
        token = _service(settings).authenticate(session, payload.email, payload.password)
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
