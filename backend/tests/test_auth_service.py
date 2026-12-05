from datetime import datetime, timezone
import uuid

import pytest

from app.auth.security import AuthenticationError, JWTCodec, PasswordHasher
from app.auth.service import AuthService


class FakeSession:
    def __init__(self, user=None):
        self.user = user
        self.flushes = 0

    def execute(self, query):
        class Result:
            def __init__(self, user):
                self.user = user

            def scalar_one_or_none(self):
                return self.user

        return Result(self.user)

    def flush(self):
        self.flushes += 1

    def get(self, model, user_id):
        return self.user if self.user and self.user.id == user_id else None


def user(password="secret"):
    return type(
        "UserStub",
        (),
        {
            "id": uuid.uuid4(),
            "email": "user@example.com",
            "password_hash": PasswordHasher().hash(password),
            "is_active": True,
            "token_version": 0,
            "failed_login_count": 0,
            "locked_until": None,
        },
    )()


def service():
    return AuthService(JWTCodec("x" * 32, clock=lambda: 1_000), max_failures=2, lock_seconds=60)


def test_authenticate_issues_token_and_resets_failures():
    u = user()
    u.failed_login_count = 1
    session = FakeSession(u)
    token = service().authenticate(session, " USER@example.com ", "secret", datetime.now(timezone.utc))
    assert service().jwt.decode(token).subject == str(u.id)
    assert u.failed_login_count == 0 and u.locked_until is None


def test_failed_login_is_throttled_without_revealing_account_state():
    u = user()
    session = FakeSession(u)
    auth = service()
    now = datetime.now(timezone.utc)
    for _ in range(2):
        with pytest.raises(AuthenticationError, match="Invalid email or password"):
            auth.authenticate(session, "user@example.com", "wrong", now)
    assert u.locked_until is not None and session.flushes == 2
    with pytest.raises(AuthenticationError, match="Invalid email or password"):
        auth.authenticate(session, "user@example.com", "secret", now)


def test_token_version_revokes_existing_token():
    u = user()
    session = FakeSession(u)
    auth = service()
    token = auth.authenticate(session, u.email, "secret")
    assert auth.current_user(session, token) is u
    AuthService.revoke_all_tokens(u)
    with pytest.raises(AuthenticationError):
        auth.current_user(session, token)

