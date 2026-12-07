"""Password hashing and signed access-token primitives.

The module has no web-framework dependency so the CLI and HTTP layers can share
the same security implementation. Tokens are deliberately short-lived and carry
the user's database token version, allowing all existing tokens to be revoked.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any


class AuthenticationError(ValueError):
    """Raised for invalid credentials or invalid access tokens."""


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


class PasswordHasher:
    """Hash passwords with memory-hard scrypt and constant-time verification."""

    algorithm = "scrypt"
    n = 2**15
    r = 8
    p = 1
    salt_bytes = 16
    key_bytes = 32

    def hash(self, password: str) -> str:
        raw = self._password_bytes(password)
        salt = secrets.token_bytes(self.salt_bytes)
        key = hashlib.scrypt(
            raw, salt=salt, n=self.n, r=self.r, p=self.p, dklen=self.key_bytes, maxmem=128 * 1024 * 1024
        )
        return f"{self.algorithm}${self.n}${self.r}${self.p}${_b64encode(salt)}${_b64encode(key)}"

    def verify(self, password: str, encoded: str) -> bool:
        try:
            algorithm, n, r, p, salt, expected = encoded.split("$", 5)
            if algorithm != self.algorithm:
                return False
            actual = hashlib.scrypt(
                self._password_bytes(password),
                salt=_b64decode(salt),
                n=int(n),
                r=int(r),
                p=int(p),
                dklen=len(_b64decode(expected)),
                maxmem=128 * 1024 * 1024,
            )
            return hmac.compare_digest(actual, _b64decode(expected))
        except (ValueError, TypeError, OverflowError):
            return False

    @staticmethod
    def _password_bytes(password: str) -> bytes:
        if not isinstance(password, str) or not password:
            raise AuthenticationError("Password must not be empty.")
        raw = password.encode("utf-8")
        if len(raw) > 1024:
            raise AuthenticationError("Password is too long.")
        return raw


@dataclass(frozen=True)
class AccessToken:
    subject: str
    token_version: int
    issued_at: int
    expires_at: int
    token_id: str


class JWTCodec:
    """Minimal HS256 JWT codec with strict claim validation."""

    algorithm = "HS256"

    def __init__(self, secret: str, ttl_seconds: int = 900, clock=time.time):
        if not isinstance(secret, str) or len(secret.encode("utf-8")) < 32:
            raise ValueError("AUTH_JWT_SECRET must be at least 32 bytes.")
        if ttl_seconds < 60 or ttl_seconds > 86_400:
            raise ValueError("JWT access-token TTL must be between 60 and 86400 seconds.")
        self._secret = secret.encode("utf-8")
        self.ttl_seconds = ttl_seconds
        self._clock = clock

    def encode(self, subject: str, token_version: int) -> str:
        if not subject or int(token_version) < 0:
            raise ValueError("A non-empty subject and non-negative token version are required.")
        now = int(self._clock())
        header = {"alg": self.algorithm, "typ": "JWT"}
        claims = {
            "sub": subject,
            "iat": now,
            "exp": now + self.ttl_seconds,
            "ver": int(token_version),
            "jti": secrets.token_urlsafe(16),
        }
        encoded_header = _b64encode(json.dumps(header, separators=(",", ":")).encode())
        encoded_claims = _b64encode(json.dumps(claims, separators=(",", ":")).encode())
        signing_input = f"{encoded_header}.{encoded_claims}".encode("ascii")
        signature = _b64encode(hmac.new(self._secret, signing_input, hashlib.sha256).digest())
        return f"{encoded_header}.{encoded_claims}.{signature}"

    def decode(self, token: str) -> AccessToken:
        try:
            encoded_header, encoded_claims, encoded_signature = token.split(".", 2)
            signing_input = f"{encoded_header}.{encoded_claims}".encode("ascii")
            expected = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
            # Compare the canonical, unpadded representation, including unused final bits.
            if not hmac.compare_digest(_b64encode(expected), encoded_signature):
                raise AuthenticationError("Invalid access token.")
            header = json.loads(_b64decode(encoded_header))
            claims: dict[str, Any] = json.loads(_b64decode(encoded_claims))
            if header.get("alg") != self.algorithm or header.get("typ") != "JWT":
                raise AuthenticationError("Invalid access token.")
            now = int(self._clock())
            if int(claims["exp"]) <= now or int(claims["iat"]) > now + 30:
                raise AuthenticationError("Access token is expired or not yet valid.")
            return AccessToken(
                subject=str(claims["sub"]),
                token_version=int(claims["ver"]),
                issued_at=int(claims["iat"]),
                expires_at=int(claims["exp"]),
                token_id=str(claims["jti"]),
            )
        except (AuthenticationError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            raise AuthenticationError("Invalid access token.") from None

