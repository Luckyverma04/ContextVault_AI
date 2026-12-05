import uuid

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app.api.auth import get_current_user, require_admin
from app.auth.security import JWTCodec, PasswordHasher
from app.core.config import Settings


class FakeSession:
    def __init__(self, user):
        self.user = user

    def get(self, model, user_id):
        return self.user if self.user.id == user_id else None


def make_user(*, active=True, admin=False):
    return type(
        "UserStub",
        (),
        {
            "id": uuid.uuid4(),
            "email": "api@example.com",
            "password_hash": PasswordHasher().hash("secret"),
            "is_active": active,
            "is_admin": admin,
            "token_version": 0,
        },
    )()


def settings():
    return Settings(auth_jwt_secret="x" * 32)


def credentials_for(user):
    token = JWTCodec("x" * 32).encode(str(user.id), user.token_version)
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def test_bearer_dependency_resolves_active_user():
    user = make_user()
    assert get_current_user(credentials_for(user), FakeSession(user), settings()) is user


def test_missing_or_invalid_bearer_token_is_401():
    user = make_user()
    with pytest.raises(HTTPException) as missing:
        get_current_user(None, FakeSession(user), settings())
    assert missing.value.status_code == 401

    bad = HTTPAuthorizationCredentials(scheme="Bearer", credentials="not-a-token")
    with pytest.raises(HTTPException) as invalid:
        get_current_user(bad, FakeSession(user), settings())
    assert invalid.value.status_code == 401


def test_disabled_user_is_rejected():
    user = make_user(active=False)
    with pytest.raises(HTTPException) as exc:
        get_current_user(credentials_for(user), FakeSession(user), settings())
    assert exc.value.status_code == 401


def test_admin_dependency_distinguishes_user_and_admin():
    user = make_user()
    with pytest.raises(HTTPException) as exc:
        require_admin(user)
    assert exc.value.status_code == 403
    admin = make_user(admin=True)
    assert require_admin(admin) is admin
