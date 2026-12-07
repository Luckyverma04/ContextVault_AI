import pytest

from app.auth.security import AuthenticationError, JWTCodec, PasswordHasher


def test_password_hash_round_trip_and_wrong_password():
    hasher = PasswordHasher()
    encoded = hasher.hash("correct horse battery staple")
    assert encoded.startswith("scrypt$")
    assert hasher.verify("correct horse battery staple", encoded)
    assert not hasher.verify("wrong", encoded)


def test_password_hashes_are_salted_and_malformed_hashes_fail():
    hasher = PasswordHasher()
    assert hasher.hash("same") != hasher.hash("same")
    assert not hasher.verify("same", "not-a-password-hash")


def test_jwt_round_trip_and_signature_validation():
    codec = JWTCodec("x" * 32, clock=lambda: 1_000)
    token = codec.encode("user-1", 4)
    claims = codec.decode(token)
    assert claims.subject == "user-1" and claims.token_version == 4
    with pytest.raises(AuthenticationError):
        codec.decode(token[:-1] + ("a" if token[-1] != "a" else "b"))


def test_jwt_rejects_noncanonical_signature_padding():
    codec = JWTCodec("x" * 32, clock=lambda: 1_000)
    with pytest.raises(AuthenticationError):
        codec.decode(codec.encode("user-1", 4) + "=")


def test_jwt_expiry_and_secret_requirements():
    with pytest.raises(ValueError):
        JWTCodec("short")
    codec = JWTCodec("x" * 32, clock=lambda: 1_000)
    token = codec.encode("user-1", 0)
    expired = JWTCodec("x" * 32, clock=lambda: 2_000)
    with pytest.raises(AuthenticationError):
        expired.decode(token)
