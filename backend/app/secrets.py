"""HKDF + AES-256-GCM secret encryption for persisting API keys and tokens in PostgreSQL."""
from __future__ import annotations

import base64
import logging
import os
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

log = logging.getLogger(__name__)

PREFIX = "enc:v1:"
_SALT = b"contextvault"
_INFO = b"stored-secrets-v1"


def _derive_key(key_material: str | None = None) -> bytes:
    secret = (
        key_material
        or os.getenv("SECRETS_KEY")
        or os.getenv("AUTH_JWT_SECRET")
        or "dev-only-contextvault-secret"
    )
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_SALT,
        info=_INFO,
    ).derive(secret.encode("utf-8"))


def is_encrypted(value: object) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def encrypt(plain: str | None, *, key_material: str | None = None) -> str | None:
    """Encrypt `plain` with AES-256-GCM (`enc:v1:<iv>:<tag>:<ciphertext>`)."""
    if plain is None or plain == "" or is_encrypted(plain):
        return plain
    iv = os.urandom(12)
    aes = AESGCM(_derive_key(key_material))
    combined = aes.encrypt(iv, str(plain).encode("utf-8"), None)
    ct, tag = combined[:-16], combined[-16:]
    parts = [base64.b64encode(part).decode("ascii") for part in (iv, tag, ct)]
    return PREFIX + ":".join(parts)


def decrypt(value: str | None, *, key_material: str | None = None) -> str:
    """Decrypt an `enc:v1:` payload; plaintext values pass through unchanged."""
    if not value:
        return ""
    if not is_encrypted(value):
        return value
    try:
        iv_b64, tag_b64, ct_b64 = value[len(PREFIX) :].split(":", 2)
        iv = base64.b64decode(iv_b64)
        tag = base64.b64decode(tag_b64)
        ct = base64.b64decode(ct_b64)
        aes = AESGCM(_derive_key(key_material))
        return aes.decrypt(iv, ct + tag, None).decode("utf-8")
    except (ValueError, InvalidTag):
        log.warning("Stored encrypted secret could not be decrypted (check SECRETS_KEY / AUTH_JWT_SECRET).")
        return ""


def redact_secret(text: object, *secrets_to_mask: str | None) -> str:
    """Scrub any supplied secret values from a log or error string."""
    cleaned = str(text or "")
    for secret in secrets_to_mask:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "••••" + secret[-4:])
    return cleaned
