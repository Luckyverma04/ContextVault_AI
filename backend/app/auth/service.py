"""Database-backed authentication service shared by CLI and HTTP adapters."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.auth.security import AccessToken, AuthenticationError, JWTCodec, PasswordHasher
from app.db.models import User


class AuthService:
    """Authenticate users without committing the caller's transaction."""

    def __init__(
        self,
        jwt: JWTCodec,
        hasher: Optional[PasswordHasher] = None,
        max_failures: int = 5,
        lock_seconds: int = 300,
    ):
        if max_failures < 1 or lock_seconds < 1:
            raise ValueError("Login-throttle settings must be positive.")
        self.jwt = jwt
        self.hasher = hasher or PasswordHasher()
        self.max_failures = max_failures
        self.lock_seconds = lock_seconds
        self._dummy_hash: Optional[str] = None  # computed lazily: scrypt is deliberately slow

    def authenticate(self, session: Session, email: str, password: str, now: Optional[datetime] = None) -> str:
        """Return an access token or raise one generic authentication error."""
        current = now or datetime.now(timezone.utc)
        normalized = email.strip().lower() if isinstance(email, str) else ""
        user = session.execute(select(User).where(func.lower(User.email) == normalized)).scalar_one_or_none()

        if user is None:
            self.hasher.verify(password, self._timing_dummy_hash())
            raise AuthenticationError("Invalid email or password.")

        if not user.is_active or (user.locked_until is not None and user.locked_until > current):
            raise AuthenticationError("Invalid email or password.")

        if not self.hasher.verify(password, user.password_hash):
            user.failed_login_count += 1
            if user.failed_login_count >= self.max_failures:
                user.locked_until = current + timedelta(seconds=self.lock_seconds)
            session.flush()
            raise AuthenticationError("Invalid email or password.")

        user.failed_login_count = 0
        user.locked_until = None
        session.flush()
        return self.jwt.encode(str(user.id), user.token_version)

    def _timing_dummy_hash(self) -> str:
        """Hash used to equalise timing for unknown emails; built once, on first use."""
        if self._dummy_hash is None:
            self._dummy_hash = self.hasher.hash(secretsafe_placeholder())
        return self._dummy_hash

    def current_user(self, session: Session, token: str) -> User:
        claims: AccessToken = self.jwt.decode(token)
        try:
            user_id = uuid.UUID(claims.subject)
        except ValueError:
            raise AuthenticationError("Invalid access token.") from None
        user = session.get(User, user_id)
        if user is None or not user.is_active or user.token_version != claims.token_version:
            raise AuthenticationError("Invalid access token.")
        return user

    @staticmethod
    def revoke_all_tokens(user: User) -> None:
        user.token_version += 1

    def register(self, session: Session, email: str, password: str) -> tuple[User, str]:
        """Register a standard non-admin user and return `(user, access_token)`."""
        normalized = email.strip().lower() if isinstance(email, str) else ""
        if not normalized or "@" not in normalized or "." not in normalized.split("@", 1)[-1] or len(normalized) > 320:
            raise ValueError("Enter a valid email address.")
        if not isinstance(password, str) or len(password) < 8 or len(password) > 200:
            raise ValueError("Password must be between 8 and 200 characters.")

        existing = session.execute(select(User).where(func.lower(User.email) == normalized)).scalar_one_or_none()
        if existing is not None:
            raise AuthenticationError("An account with this email already exists.")

        user = User(
            email=normalized,
            password_hash=self.hasher.hash(password),
            is_active=True,
            is_admin=False,
            token_version=0,
        )
        session.add(user)
        session.flush()
        token = self.jwt.encode(str(user.id), user.token_version)
        return user, token


def secretsafe_placeholder() -> str:
    """Return a fixed dummy input; it is never accepted as a real credential."""
    return "contextvault-dummy-password-for-timing-only"
