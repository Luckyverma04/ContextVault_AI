"""Tests for ScriptForge-adapted platform capabilities:
- Encrypted secret store (HKDF + AES-256-GCM) & persisted DB settings
- Smart model cascade, error classification, cooldowns, fault injection & 400 thinkingConfig strip
- 46-hour Cloud Media upload reuse cache
- Rolling 24-hour user quotas & deterministic notifications
- Granular per-document & deck sharing RBAC (owner / editor / viewer / link-share)
- AI telemetry, upload timings, analytics summary/CSV, and private Cache-Control middleware
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
import uuid

from fastapi import HTTPException
import pytest

from app import secrets
from app.api import main as api_main
from app.core.config import Settings, get_db_setting, persist_cloud_api_key, set_db_setting
from app.db.models import AiCallTelemetry, Document, SystemSetting, UploadJob, User
from app.services import gemini, model_router, sharing, telemetry, usage


class _FakeSession:
    def __init__(self) -> None:
        self.store: dict[str, SystemSetting] = {}

    def get(self, model, key):
        if model is SystemSetting:
            return self.store.get(key)
        return None

    def add(self, obj) -> None:
        if isinstance(obj, SystemSetting):
            self.store[obj.key] = obj

    def delete(self, obj) -> None:
        if isinstance(obj, SystemSetting):
            self.store.pop(obj.key, None)


class _FakeResponse:
    def __init__(self, status_code: int, body: dict | str | None = None):
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.text = body if isinstance(body, str) else json.dumps(self._body)
        self.headers = {}

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 400

    def json(self):
        return self._body if isinstance(self._body, dict) else json.loads(self._body)


@pytest.fixture(autouse=True)
def _clean_router_and_media():
    import os
    from app.core import config as core_config
    orig_env_key = os.environ.get("GEMINI_API_KEY")
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)
    gemini._media_handle_cache.clear()
    yield
    if orig_env_key is None:
        os.environ.pop("GEMINI_API_KEY", None)
    else:
        os.environ["GEMINI_API_KEY"] = orig_env_key
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)
    gemini._media_handle_cache.clear()


# ---------------------------------------------------------------------------
# 1. Encrypted secret store & DB settings
# ---------------------------------------------------------------------------


def test_secret_store_roundtrip_wrong_key_and_redact():
    raw = "AIzaSy-very-secret-test-key-9876"
    token = secrets.encrypt(raw, key_material="master-secret-a")
    assert token is not None and secrets.is_encrypted(token)
    assert raw not in token
    assert secrets.decrypt(token, key_material="master-secret-a") == raw
    assert secrets.decrypt(token, key_material="wrong-master-secret") == ""
    assert secrets.decrypt("plaintext-legacy", key_material="master-secret-a") == "plaintext-legacy"

    masked = secrets.redact_secret(f"Failed calling key={raw}", raw)
    assert raw not in masked
    assert "••••9876" in masked


def test_persist_cloud_api_key_writes_encrypted_db_setting_and_env(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    sess = _FakeSession()

    persist_cloud_api_key("AIza-test-db-1234", env_path=env_file, session=sess)
    stored = sess.store.get("cloud_api_key")
    assert stored is not None
    assert secrets.is_encrypted(stored.encrypted_value)
    assert get_db_setting(sess, "cloud_api_key") == "AIza-test-db-1234"
    assert "GEMINI_API_KEY='AIza-test-db-1234'" in env_file.read_text(encoding="utf-8")

    # Plaintext DB setting also works via set_db_setting/get_db_setting
    set_db_setting(sess, "daily_limit", "15")
    assert get_db_setting(sess, "daily_limit") == "15"
    set_db_setting(sess, "daily_limit", None)
    assert get_db_setting(sess, "daily_limit") is None


# ---------------------------------------------------------------------------
# 2. Model cascade, error classification, cooldowns, FAKE_QUOTA_FILE & 400 strip
# ---------------------------------------------------------------------------


def test_classify_error_variants_and_strict_lower_flash_filter():
    day_body = json.dumps({
        "error": {
            "message": "Quota exceeded per day",
            "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "RequestsPerDay", "quotaValue": "250"}]}],
        }
    })
    min_body = json.dumps({
        "error": {
            "message": "Rate limit per minute",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerMinute"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "42s"},
            ],
        }
    })
    assert model_router.classify_error(429, day_body)["kind"] == "day"
    assert "250" in model_router.classify_error(429, day_body)["detail"]
    m = model_router.classify_error(429, min_body)
    assert m["kind"] == "minute"
    assert m["wait_sec"] == 42
    assert model_router.classify_error(503, "{}")["kind"] == "overloaded"
    assert model_router.classify_error(404, "{}")["kind"] == "missing"
    assert model_router.classify_error(400, '{"error":{"message":"Unknown name thinkingConfig"}}')["kind"] == "bad_param"

    s = Settings(
        gemini_model="gemini-3.8-flash",
        gemini_flash_fallback_chain="gemini-2.5-flash,gemini-3.1-pro,gemini-3.1-flash-lite,gemini-3.0-flash",
        gemini_fallback_model="gemini-2.5-flash-lite",
    )
    assert model_router.model_order(s) == ["gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-3.0-flash"]


def test_thinking_config_400_strips_and_retries_and_daily_exhaustion_fails_fast(monkeypatch):
    seen_payloads: list[dict] = []

    def fake_post(url, json=None, **_kw):
        seen_payloads.append(dict(json or {}))
        if len(seen_payloads) == 1:
            return _FakeResponse(400, {"error": {"message": "Invalid JSON payload: Unknown name thinkingConfig"}})
        return _FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "Stripped ok."}]}}]})

    monkeypatch.setattr(gemini.requests, "post", fake_post)
    s = Settings(gemini_api_key="key-1234", gemini_model="gemini-3.8-flash")
    out = gemini.generate("Hello", s)
    assert out == "Stripped ok."
    assert len(seen_payloads) == 2
    assert "thinkingConfig" in seen_payloads[0]["generationConfig"]
    assert "thinkingConfig" not in seen_payloads[1]["generationConfig"]

    # Inject PerDay limit across both tiers -> fast fail on remaining models once resting
    model_router.set_fake_faults({
        "gemini-3.8-flash": {"status": 429, "body": {"error": {"message": "PerDay quota exceeded"}}},
        "gemini-3.1-flash-lite": {"status": 429, "body": {"error": {"message": "PerDay quota exceeded"}}},
    })
    with pytest.raises(gemini.GeminiError):
        gemini.generate("Hello", s)
    assert model_router.resting_until("gemini-3.8-flash") > 0
    assert model_router.resting_until("gemini-3.1-flash-lite") > 0
    assert model_router.available_models(s) == []

    with pytest.raises(gemini.GeminiError) as fast_exc:
        gemini.generate("Hello again", s)
    assert "currently resting" in str(fast_exc.value).lower()
    assert "gemini" not in str(fast_exc.value).lower()


def test_overload_backoff_streak_escalates_and_clear_resets():
    s = Settings(gemini_api_key="key-1234", gemini_model="gemini-3.8-flash")
    info = {"kind": "overloaded", "detail": "Temporary spike", "wait_sec": 60}
    w1 = model_router.rest_model("gemini-3.8-flash", info)
    w2 = model_router.rest_model("gemini-3.8-flash", info)
    w3 = model_router.rest_model("gemini-3.8-flash", info)
    assert (w1, w2, w3) == (60, 120, 300)
    assert model_router.clear_model("gemini-3.8-flash") is True
    assert model_router.resting_until("gemini-3.8-flash") == 0.0
    assert len(model_router.router_status(s)["cascade"]) >= 1


# ---------------------------------------------------------------------------
# 3. 46-hour Cloud Media upload reuse cache
# ---------------------------------------------------------------------------


def test_cloud_media_46h_reuse_and_reupload_on_gone_or_expired(tmp_path, monkeypatch):
    sample = tmp_path / "lecture.mp4"
    sample.write_bytes(b"video-bytes-123456")
    s = Settings(gemini_api_key="key-1234")
    cached = {
        "file_name": "files/cached-1",
        "file_uri": "https://example.invalid/files/cached-1",
        "size_bytes": sample.stat().st_size,
        "mime_type": "video/mp4",
        "cached_at": 1_000_000_000.0,
    }
    monkeypatch.setattr(gemini.time, "time", lambda: 1_000_000_000.0 + 3600)

    # ACTIVE handle within 46h -> reused without uploading
    model_router.set_fake_faults({"_files": {"files/cached-1": "ACTIVE"}})
    reused = gemini.upload_or_reuse_media(sample, "lecture.mp4", "video/mp4", s, cached_entry=cached)
    assert reused["reused"] is True
    assert reused["file_name"] == "files/cached-1"

    # GONE handle -> triggers fresh upload (use FAKE_AI=1 to keep test offline)
    monkeypatch.setenv("FAKE_AI", "1")
    model_router.set_fake_faults({"_files": {"files/cached-1": "GONE"}})
    reuploaded = gemini.upload_or_reuse_media(sample, "lecture.mp4", "video/mp4", s, cached_entry=cached)
    assert reuploaded["reused"] is False
    assert reuploaded["file_name"] != "files/cached-1"

    # Older than 46 hours -> expired even if ACTIVE
    monkeypatch.setattr(gemini.time, "time", lambda: 1_000_000_000.0 + gemini.MEDIA_CACHE_TTL_SECONDS + 10)
    model_router.set_fake_faults({"_files": {"files/cached-1": "ACTIVE"}})
    expired = gemini.upload_or_reuse_media(sample, "lecture.mp4", "video/mp4", s, cached_entry=cached)
    assert expired["reused"] is False


# ---------------------------------------------------------------------------
# 4. Rolling 24h user quotas & threshold notifications
# ---------------------------------------------------------------------------


def test_rolling_24h_usage_and_threshold_notifications():
    now = 1_750_000_000.0
    starts = [now - 86_000, now - 7_200, now - 3_600, now - 1_800, now - 900]
    summary = usage.compute_usage(starts, 5, now=now, is_admin=False)
    assert summary["used"] == 5
    assert summary["left"] == 0
    assert summary["unlimited"] is False
    assert summary["next_free"] is not None

    assert usage.compute_usage(starts, 5, now=now, is_admin=True) == {"limit": 0, "unlimited": True}

    notices = usage.limit_notices(starts, 5, now=now, is_admin=False)
    kinds = [n["kind"] for n in notices]
    assert "limit_80" in kinds
    assert "limit_full" in kinds

    # Fast-forward past expiry of oldest run -> freed alert appears
    later = starts[0] + usage.DAY_SECONDS + 10
    notices_later = usage.limit_notices(starts, 5, now=later, is_admin=False)
    assert any(n["kind"] == "limit_freed" for n in notices_later)


# ---------------------------------------------------------------------------
# 5. Granular sharing RBAC
# ---------------------------------------------------------------------------


def test_granular_sharing_rbac_404_and_403():
    owner = SimpleNamespace(id=uuid.uuid4(), email="owner@example.com", is_admin=False)
    editor = SimpleNamespace(id=uuid.uuid4(), email="editor@example.com", is_admin=False)
    viewer = SimpleNamespace(id=uuid.uuid4(), email="viewer@example.com", is_admin=False)
    stranger = SimpleNamespace(id=uuid.uuid4(), email="stranger@example.com", is_admin=False)

    private_doc = SimpleNamespace(file_id="doc-1", owner_id=owner.id, extra_metadata={})
    link_viewer_doc = SimpleNamespace(file_id="doc-2", owner_id=owner.id, extra_metadata={"link_access": "viewer"})

    class _ShareSession:
        def __init__(self, doc_map):
            self.doc_map = doc_map

        def get(self, model, key, **_kw):
            if model is Document:
                return self.doc_map.get(key)
            return None

        def execute(self, stmt):
            # Minimal check via bound parameter inspection: match editor by role_for via _ShareRow
            sql_params = [str(v).lower() for v in stmt.compile().params.values()]
            if "editor@example.com" in sql_params and "doc-1" in sql_params:
                row = SimpleNamespace(role="editor")
                return SimpleNamespace(scalar_one_or_none=lambda: row)
            if "viewer@example.com" in sql_params and "doc-1" in sql_params:
                row = SimpleNamespace(role="viewer")
                return SimpleNamespace(scalar_one_or_none=lambda: row)
            return SimpleNamespace(scalar_one_or_none=lambda: None)

    sess = _ShareSession({"doc-1": private_doc, "doc-2": link_viewer_doc})

    assert api_main._owned_document(sess, "doc-1", owner, min_role="owner") is private_doc
    assert api_main._owned_document(sess, "doc-1", editor, min_role="editor") is private_doc
    assert api_main._owned_document(sess, "doc-1", viewer, min_role="viewer") is private_doc

    # Viewer cannot mutate (403)
    with pytest.raises(HTTPException) as exc_403:
        api_main._owned_document(sess, "doc-1", viewer, min_role="editor")
    assert exc_403.value.status_code == 403

    # Stranger on private doc gets 404 (not 403, avoids leaking existence)
    with pytest.raises(HTTPException) as exc_404:
        api_main._owned_document(sess, "doc-1", stranger, min_role="viewer")
    assert exc_404.value.status_code == 404

    # Link-shared doc grants viewer to signed-in stranger, blocks editor mutations (403)
    assert api_main._owned_document(sess, "doc-2", stranger, min_role="viewer") is link_viewer_doc
    with pytest.raises(HTTPException) as link_403:
        api_main._owned_document(sess, "doc-2", stranger, min_role="editor")
    assert link_403.value.status_code == 403


# ---------------------------------------------------------------------------
# 6. Telemetry, upload timings, analytics summary/CSV & private Cache-Control
# ---------------------------------------------------------------------------


def test_telemetry_summary_csv_and_upload_timings():
    uid = uuid.uuid4()
    now = datetime.now(timezone.utc)
    calls = [
        AiCallTelemetry(id=uuid.uuid4(), actor_user_id=uid, resource_id="f1", step="study_kit", engine_tier="cloud_primary", model_name="gemini-3.8-flash", status="ok", duration_ms=800, token_count=1200, fallback_used=False, created_at=now),
        AiCallTelemetry(id=uuid.uuid4(), actor_user_id=uid, resource_id="f1", step="ask", engine_tier="cloud_fallback", model_name="gemini-3.1-flash-lite", status="ok", duration_ms=1400, token_count=600, fallback_used=True, created_at=now),
        AiCallTelemetry(id=uuid.uuid4(), actor_user_id=uid, resource_id="f1", step="viva_eval", engine_tier="cloud_primary", model_name="gemini-3.8-flash", status="error", duration_ms=500, token_count=0, fallback_used=False, error_kind="overloaded", created_at=now),
    ]
    jobs = [
        UploadJob(id=uuid.uuid4(), owner_id=uid, object_key="obj-1", original_name="a.pdf", size_bytes=1024, content_type="application/pdf", status="READY", created_at=now - timedelta(seconds=5), completed_at=now),
    ]
    docs = [
        Document(file_id="f1", owner_id=uid, root_file_id="f1", name="a.pdf", source_path="", source_type="pdf", sha256="0" * 64, status="READY", extra_metadata={"study_progress": {"best_quiz_pct": 90}}),
    ]

    class _AnalyticsSession:
        def scalars(self, stmt):
            sql = str(stmt)
            if "ai_call_telemetry" in sql:
                return calls
            if "upload_jobs" in sql:
                return jobs
            if "documents" in sql:
                return docs
            return []

    sess = _AnalyticsSession()
    telemetry.record_upload_piece(upload_id="up-1", actor_email="a@example.com", offset=0, bytes_count=1_048_576, size_bytes=1_048_576, duration_ms=500, done=True)
    summary = telemetry.build_analytics_summary(sess, actor_user_id=uid, is_admin=True, days=14)
    assert summary["overview"]["total_calls"] == 3
    assert summary["overview"]["ok_calls"] == 2
    assert summary["overview"]["fallback_calls"] == 1
    assert summary["overview"]["total_tokens"] == 1800
    assert summary["overview"]["avg_quiz_pct"] == 90
    assert summary["upload_timings"]["uploads"][0]["total_mb"] == 1.0

    csv_text = telemetry.export_telemetry_csv(sess, actor_user_id=uid, is_admin=False, days=14)
    assert csv_text.startswith("Timestamp,Step,Engine,Status,DurationMs,Tokens,FallbackUsed,ErrorKind\n")
    assert "gemini" not in csv_text.lower()
    assert "ollama" not in csv_text.lower()


@pytest.mark.anyio
async def test_private_cache_control_middleware_sets_header():
    class _DummyResp:
        def __init__(self):
            self.headers: dict[str, str] = {}

    async def _call_next(_req):
        return _DummyResp()

    resp = await api_main._private_cache_control(SimpleNamespace(), _call_next)
    assert resp.headers["Cache-Control"] == "private, no-store"
