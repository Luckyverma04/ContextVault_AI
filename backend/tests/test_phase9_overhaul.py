"""Tests for 503 auto-retry/fallback, white-label sanitization, multi-user RBAC/registration, and Admin AI config."""
from __future__ import annotations

from types import SimpleNamespace
import uuid

import pytest

from app.auth.security import AuthenticationError, JWTCodec, PasswordHasher
from app.auth.service import AuthService
from app.core import config as core_config
from app.core.config import Settings, masked_api_key, persist_cloud_api_key
from app.db.models import Document, User
from app.services import gemini, llm, model_router


@pytest.fixture(autouse=True)
def _reset_model_router_state(monkeypatch):
    import os
    orig_env_key = os.environ.get("GEMINI_API_KEY")
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)
    yield
    if orig_env_key is None:
        os.environ.pop("GEMINI_API_KEY", None)
    else:
        os.environ["GEMINI_API_KEY"] = orig_env_key
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)


class _FakeResponse:
    def __init__(self, status_code: int, body: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._body = body or {}
        self.headers = headers or {}
        self.text = str(self._body)

    def json(self):
        return self._body


def test_strict_lower_flash_chain():
    settings = Settings(gemini_flash_fallback_chain="gemini-2.5-flash,gemini-3.5-flash,gemini-3.1-pro,gemini-3.1-flash-lite,gemini-2.0-flash,gemini-3.1-flash-lite")
    assert gemini._model_candidates(settings)[1:] == ["gemini-3.1-flash-lite", "gemini-2.0-flash"]


def test_context_error_is_retryable_but_bad_key_is_not():
    assert gemini._is_retryable_error(gemini.GeminiError("400 context window exceeded"))
    assert not gemini._is_retryable_error(gemini.GeminiError("400 invalid API key"))


def test_retry_preserves_job_and_engine(monkeypatch):
    from app.api import main as api
    job = SimpleNamespace(id=uuid.uuid4(), status="FAILED", bytes_received=10, size_bytes=10, engine_mode="cloud", error_message="failed")
    monkeypatch.setattr(api, "_visible_upload", lambda *a, **k: job)
    monkeypatch.setattr(api, "_upload_details", lambda job: {"status": job.status})
    calls = []
    monkeypatch.setattr(api, "enqueue_upload", lambda *a, **k: calls.append((a,k)))
    result = api.retry_upload(job.id, None, SimpleNamespace(commit=lambda: None), Settings())
    assert result["status"] == "UPLOADED"
    assert calls[0][1]["engine_mode"] == "cloud"


def test_api_key_special_characters_round_trip(tmp_path):
    from dotenv import dotenv_values
    target = tmp_path / ".env"
    key = "abc'\\#special-key"
    persist_cloud_api_key(key, target)
    assert dotenv_values(target)["GEMINI_API_KEY"] == key
    with pytest.raises(ValueError):
        persist_cloud_api_key("secret\nINJECTED=1", target)


def test_503_exponential_backoff_retry_recovers_on_third_attempt(monkeypatch):
    sleeps: list[float] = []
    calls: list[str] = []
    monkeypatch.setattr(gemini.time, "sleep", lambda sec: sleeps.append(sec))

    def fake_post(url, **_kw):
        calls.append(url)
        if len(calls) < 3:
            return _FakeResponse(503, {"error": {"message": "Gemini model high demand"}})
        return _FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "Recovered answer [1]."}]}}]})

    monkeypatch.setattr(gemini.requests, "post", fake_post)
    s = Settings(gemini_api_key="test-key-1234", gemini_model="gemini-3.8-flash")
    assert gemini.generate("Question", s) == "Recovered answer [1]."
    assert len(calls) == 3
    assert sleeps == pytest.approx([0.6, 1.2])


def test_503_exhaustion_falls_back_to_flash_and_sanitizes_errors(monkeypatch):
    sleeps: list[float] = []
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(gemini.time, "sleep", lambda sec: sleeps.append(sec))

    def fake_post(url, json=None, **_kw):
        seen.append((url, json or {}))
        if "gemini-3.8-flash" in url:
            return _FakeResponse(503, {"error": {"message": "Gemini temporarily overloaded"}})
        return _FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "{\"ok\": true}"}]}}]})

    monkeypatch.setattr(gemini.requests, "post", fake_post)
    s = Settings(gemini_api_key="test-key-1234", gemini_model="gemini-3.8-flash", gemini_fallback_model="gemini-3.1-flash-lite")
    parsed = gemini.generate_json("Build quiz JSON", s)
    assert parsed == {"ok": True}
    # 3 primary attempts + 1 successful fallback attempt
    assert len(seen) == 4
    assert "gemini-3.1-flash-lite:generateContent" in seen[-1][0]
    assert seen[-1][1]["generationConfig"]["temperature"] == 0.15

    # When both models return 503, surfaced error is white-labeled without vendor leakage
    monkeypatch.setattr(
        gemini.requests,
        "post",
        lambda *_a, **_kw: _FakeResponse(503, {"error": {"message": "Google Gemini spike"}}),
    )
    with pytest.raises(gemini.GeminiError) as exc_info:
        gemini.generate("Question", s)
    err_msg = str(exc_info.value)
    assert "Cloud AI Engine error 503" in err_msg
    assert "gemini" not in err_msg.lower()
    assert "google" not in err_msg.lower()


def test_sanitize_error_message_and_mode_aliases():
    cleaned = llm.sanitize_error_message("GEMINI_API_KEY invalid for gemini-3.8-flash or Ollama `ollama serve`")
    assert "gemini" not in cleaned.lower()
    assert "ollama" not in cleaned.lower()
    assert "Cloud AI Engine" in cleaned
    assert llm.normalize_mode_alias("cloud") == "gemini"
    assert llm.normalize_mode_alias("local") == "ollama"
    assert llm.normalize_mode_alias("auto") == "auto"


def test_multi_user_registration_and_document_isolation():
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    from app.api import main as api_main
    from app.api.auth import require_admin

    auth = AuthService(JWTCodec("s" * 32), PasswordHasher())
    users_by_email: dict[str, User] = {}

    class FakeSession:
        def __init__(self):
            self.added: list[object] = []

        def execute(self, stmt):
            sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))
            found = None
            for email, u in users_by_email.items():
                if email in sql.lower():
                    found = u
                    break
            return SimpleNamespace(scalar_one_or_none=lambda: found)

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            users_by_email[obj.email] = obj
            self.added.append(obj)

        def flush(self):
            pass

        def get(self, model, key):
            if model is Document:
                return docs.get(key)
            return None

    sess = FakeSession()
    user_a, tok_a = auth.register(sess, "Alice@Example.com", "strong-pass-123")
    assert user_a.email == "alice@example.com"
    assert user_a.is_admin is False
    assert auth.jwt.decode(tok_a).subject == str(user_a.id)

    with pytest.raises(AuthenticationError, match="already exists"):
        auth.register(sess, "alice@example.com", "strong-pass-123")

    with pytest.raises(ValueError, match="8 and 200"):
        auth.register(sess, "bob@example.com", "short")

    user_b, _ = auth.register(sess, "bob@example.com", "strong-pass-456")
    docs = {
        "doc-alice": SimpleNamespace(file_id="doc-alice", owner_id=user_a.id, name="alice.pdf"),
    }
    assert api_main._owned_document(sess, "doc-alice", user_a).name == "alice.pdf"
    with pytest.raises(fastapi.HTTPException) as iso_err:
        api_main._owned_document(sess, "doc-alice", user_b)
    assert iso_err.value.status_code == 404

    with pytest.raises(fastapi.HTTPException) as rbac_err:
        require_admin(user_a)
    assert rbac_err.value.status_code == 403


def test_admin_ai_config_persistence_hot_reload_and_whitelabel_system_config(tmp_path, monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    from app.api import main as api_main

    env_file = tmp_path / ".env"
    env_file.write_text("POSTGRES_PORT=5432\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(core_config, "REPO_ROOT", tmp_path)

    # Clear and restore safely via monkeypatch after test
    orig_persist = persist_cloud_api_key
    monkeypatch.setattr(
        api_main,
        "persist_cloud_api_key",
        lambda key, **kw: orig_persist(key, env_path=env_file, **kw),
    )
    monkeypatch.setattr(api_main.gemini, "test_connectivity", lambda s: {"ok": True, "message": "Connected ok"})

    admin = SimpleNamespace(id=uuid.uuid4(), email="admin@cv.ai", is_active=True, is_admin=True)
    audits = []
    commits = []
    session = SimpleNamespace(commit=lambda: commits.append(True))
    monkeypatch.setattr(api_main, "record_audit", lambda _s, **kw: audits.append(kw))

    assert masked_api_key(None) == ("Not Configured", None)
    assert masked_api_key("AIzaSySecretKey5678") == ("Configured ••••5678", "5678")

    initial = api_main.get_admin_ai_config(admin, session, Settings(gemini_api_key=None))
    assert initial["cloud_configured"] is False
    assert initial["masked_key"] == "Not Configured"

    # Short key rejected
    with pytest.raises(fastapi.HTTPException) as bad_key:
        api_main.update_admin_ai_config(
            api_main.AdminAiConfigUpdateRequest(cloud_api_key="tiny"),
            admin,
            session,
            Settings(),
        )
    assert bad_key.value.status_code == 422

    updated = api_main.update_admin_ai_config(
        api_main.AdminAiConfigUpdateRequest(cloud_api_key="AIzaSyLiveKey99887766", test_connection=True),
        admin,
        session,
        Settings(),
    )
    assert updated["cloud_configured"] is True
    assert updated["masked_key"] == "Configured ••••7766"
    assert updated["connection_test"] == {"ok": True, "message": "Connected ok"}
    from dotenv import dotenv_values
    assert dotenv_values(env_file)["GEMINI_API_KEY"] == "AIzaSyLiveKey99887766"
    assert "POSTGRES_PORT=5432" in env_file.read_text(encoding="utf-8")
    assert audits[-1]["action"] == "admin.ai_config.updated"
    assert "AIzaSy" not in str(audits[-1])  # never logs raw secret

    # Hot-reloaded in Settings without restart
    reloaded = core_config.get_settings()
    assert reloaded.gemini_api_key == "AIzaSyLiveKey99887766"

    # Public /system/ai-config is strictly white-labeled
    sys_cfg = api_main.get_ai_config(SimpleNamespace(id=uuid.uuid4(), is_admin=False), session, reloaded)
    assert sys_cfg["cloud_configured"] is True
    assert sys_cfg["active_engine"] == "cloud"
    serialized = str(sys_cfg).lower()
    assert "gemini" not in serialized and "ollama" not in serialized
