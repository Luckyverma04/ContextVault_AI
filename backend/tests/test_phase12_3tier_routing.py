"""Phase 12 Part B: Pro 3-tier task split, automatic Fast Edge -> Local/Cloud Vault failover, and token budget compaction."""
from __future__ import annotations

import json
from types import SimpleNamespace
import uuid

import numpy as np
import pytest
import requests

from app import secrets
from app.api import main as api_main
from app.core import config as core_config
from app.core.config import PROVIDER_SLOTS, Settings, default_provider_vault, load_provider_vault, save_provider_vault
from app.services import answering, gemini, interview, llm, model_router, openai_compat
from app.services.index_store import Index
from app.services.model_router import FailoverPermissionRequiredError


class _FakeVaultSession:
    def __init__(self):
        self.store: dict[str, object] = {}

    def get(self, model, pk):
        if model.__name__ == "SystemSetting":
            return self.store.get(pk)
        return None

    def add(self, obj):
        self.store[obj.key] = obj

    def commit(self):
        return None


class _FakeResp:
    def __init__(self, status_code: int, body: dict | str):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body) if isinstance(body, dict) else str(body)
        self.headers = {}

    def json(self):
        return self._body if isinstance(self._body, dict) else json.loads(self._body)


@pytest.fixture(autouse=True)
def _isolated_router():
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)
    yield
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)


def _configure_three_tier_vault(sess: _FakeVaultSession) -> dict:
    vault = load_provider_vault(sess, Settings())
    vault["auto_failover"] = True
    vault["providers"]["cloud_primary"]["enabled"] = True
    vault["providers"]["cloud_primary"]["keys"] = [
        {"id": "cloud_primary:0", "label": "Primary Upload Key #1", "api_key": "cloud-upload-secret-1111", "enabled": True},
    ]
    vault["providers"]["fast_edge"]["enabled"] = True
    vault["providers"]["fast_edge"]["keys"] = [
        {"id": "fast_edge:0", "label": "Fast Edge Live #1", "api_key": "fast-edge-secret-2222", "enabled": True},
    ]
    vault["providers"]["local_vault"]["enabled"] = True
    return save_provider_vault(sess, vault, settings=Settings())


def test_default_vault_uses_3tier_defaults_and_auto_failover():
    vault = default_provider_vault(Settings())
    assert vault["auto_failover"] is True
    assert vault["providers"]["fast_edge"]["base_url"] == "https://api.groq.com/openai/v1"
    assert vault["providers"]["fast_edge"]["model"] == "openai/gpt-oss-20b"
    assert vault["providers"]["local_vault"]["enabled"] is True
    assert vault["providers"]["local_vault"]["base_url"] == "http://localhost:11434/v1"
    assert vault["providers"]["local_vault"]["model"] == "qwen2.5:7b"
    assert PROVIDER_SLOTS["cloud_primary"]["role_badge"] == "Upload & Ingestion Only (Protected Quota)"


def test_strict_3tier_split_isolates_upload_from_live_interactive_tasks():
    sess = _FakeVaultSession()
    vault = _configure_three_tier_vault(sess)

    for ingestion_task in ("upload", "ingestion", "media_extract", "study_kit", "study_kit_initial", "heavy_analysis"):
        slots = model_router.select_candidate_slots(vault, ingestion_task, mode="auto")
        assert [s["provider"] for s in slots] == ["cloud_primary"]

    for live_task in ("chat", "qa", "fast_qa", "interview", "audio_interview", "audio_prefetch", "jd_questions", "ask_inside", "viva_eval", "quiz"):
        slots = model_router.select_candidate_slots(vault, live_task, mode="auto")
        providers = [s["provider"] for s in slots]
        assert providers[0] == "fast_edge"
        assert "local_vault" in providers
        assert "cloud_primary" not in providers
        local_slot = next(s for s in slots if s["provider"] == "local_vault")
        assert local_slot["api_key"] == "ollama"
        assert local_slot["keyless_local"] is True


def test_fast_edge_429_and_timeout_auto_failover_to_keyless_local_vault_never_hits_cloud_primary(monkeypatch):
    sess = _FakeVaultSession()
    vault = _configure_three_tier_vault(sess)

    cloud_hits: list[str] = []
    compat_hits: list[tuple[str, str, str]] = []

    def fake_gemini_post(url, **_kw):
        cloud_hits.append(url)
        return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "Should not be called"}]}}]})

    def fake_compat_post(url, headers=None, json=None, **_kw):
        auth = (headers or {}).get("Authorization", "")
        model = (json or {}).get("model", "")
        compat_hits.append((url, auth, model))
        if "api.groq.com" in url:
            return _FakeResp(429, {"error": {"message": "Rate limit reached on fast edge"}})
        return _FakeResp(200, {"choices": [{"message": {"content": "Recovered seamlessly by Local Vault backup."}}]})

    monkeypatch.setattr(gemini.requests, "post", fake_gemini_post)
    monkeypatch.setattr(openai_compat.requests, "post", fake_compat_post)

    s = Settings(gemini_api_key="cloud-upload-secret-1111", llm_provider="auto")
    with llm.failover_policy_context(permission_gated=True, auto_failover=True, task_type="fast_qa", vault=vault):
        out = llm.generate("Explain connection pooling", s)

    assert out == "Recovered seamlessly by Local Vault backup."
    assert cloud_hits == []  # Upload quota was NEVER touched!
    assert len(compat_hits) == 2
    assert compat_hits[0][0] == "https://api.groq.com/openai/v1/chat/completions"
    assert compat_hits[0][2] == "openai/gpt-oss-20b"
    assert compat_hits[1] == ("http://localhost:11434/v1/chat/completions", "Bearer ollama", "qwen2.5:7b")
    assert model_router.slot_resting_until("fast_edge:0") > 0

    telemetry = llm.get_last_dispatch_info()
    assert telemetry["failover_recovered"] is True
    assert telemetry["engine_used"] == "Local Vault Engine"

    # Subsequent network exception on fast_edge (if woken) also auto-recovers cleanly
    model_router.clear_slot("fast_edge:0")

    def fake_timeout_then_local(url, headers=None, json=None, **_kw):
        if "api.groq.com" in url:
            raise requests.Timeout("timed out")
        return _FakeResp(200, {"choices": [{"message": {"content": "Recovered after timeout."}}]})

    monkeypatch.setattr(openai_compat.requests, "post", fake_timeout_then_local)
    with llm.failover_policy_context(permission_gated=True, auto_failover=True, task_type="audio_interview", vault=vault):
        out2 = llm.generate("Next interview question", s)
    assert out2 == "Recovered after timeout."
    assert cloud_hits == []


def test_local_vault_optional_cloud_key_encryption_dispatch_and_admin_test(monkeypatch):
    sess = _FakeVaultSession()
    admin = SimpleNamespace(id=uuid.uuid4(), email="admin@example.com", is_active=True, is_admin=True)
    monkeypatch.setattr(api_main, "record_audit", lambda *_a, **_kw: None)

    updated = api_main.update_admin_ai_config(
        api_main.AdminAiConfigUpdateRequest(
            provider_updates={
                "local_vault": {
                    "enabled": True,
                    "base_url": "https://ollama.com/v1",
                    "model": "qwen2.5:72b",
                    "add_key": "remote-vault-cloud-key-9876",
                    "add_key_label": "Cloud Backup Key",
                },
            },
        ),
        admin,
        sess,
        Settings(gemini_api_key=None),
    )

    assert updated["auto_failover"] is True
    raw_stored = sess.store["provider_vault"].encrypted_value
    assert secrets.is_encrypted(raw_stored)
    assert "remote-vault-cloud-key-9876" not in raw_stored

    # White-label audit on public admin config JSON
    serialized = json.dumps(updated).lower()
    for vendor in ("gemini", "groq", "openrouter", "deepseek", "ollama", "remote-vault-cloud-key-9876"):
        assert vendor not in serialized

    # Live failover uses decrypted key Bearer auth on https://ollama.com/v1/chat/completions
    loaded_vault = load_provider_vault(sess, Settings(gemini_api_key=None))
    loaded_vault["providers"]["fast_edge"]["enabled"] = True
    loaded_vault["providers"]["fast_edge"]["keys"] = [
        {"id": "fast_edge:0", "label": "Fast Edge #1", "api_key": "edge-secret-1111", "enabled": True},
    ]

    seen_calls: list[tuple[str, str, str]] = []

    def fake_post(url, headers=None, json=None, **_kw):
        seen_calls.append((url, (headers or {}).get("Authorization", ""), (json or {}).get("model", "")))
        if "api.groq.com" in url:
            return _FakeResp(503, {"error": {"message": "Overloaded"}})
        return _FakeResp(200, {"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(openai_compat.requests, "post", fake_post)

    with llm.failover_policy_context(permission_gated=True, auto_failover=True, task_type="chat", vault=loaded_vault):
        res = llm.generate("Ping", Settings(gemini_api_key=None, llm_provider="auto"))
    assert res == "OK"
    assert seen_calls[-1] == ("https://ollama.com/v1/chat/completions", "Bearer remote-vault-cloud-key-9876", "qwen2.5:72b")

    # Test connectivity endpoint works with stored encrypted local_vault cloud key
    test_res = api_main.test_admin_ai_config(
        admin,
        sess,
        Settings(gemini_api_key=None),
        api_main.AdminAiKeyTestRequest(provider_id="local_vault"),
    )
    assert test_res["ok"] is True


def test_protected_cloud_fallback_and_manual_permission_gate(monkeypatch):
    sess = _FakeVaultSession()
    vault = _configure_three_tier_vault(sess)
    vault["providers"]["local_vault"]["enabled"] = False

    def always_429(_url, **_kw):
        return _FakeResp(429, {"error": {"message": "Rate limit reached"}})

    monkeypatch.setattr(openai_compat.requests, "post", always_429)

    # Even with auto_failover=True, if local_vault is unavailable, do NOT silently consume cloud_primary!
    with pytest.raises(FailoverPermissionRequiredError) as exc:
        with llm.failover_policy_context(permission_gated=True, auto_failover=True, task_type="qa", vault=vault):
            llm.generate("Hello", Settings(gemini_api_key="cloud-upload-secret-1111", llm_provider="auto"))
    assert exc.value.code == "LIMIT_REACHED_PERMISSION_REQUIRED"
    assert exc.value.available_backup_slot == "cloud_primary:0"

    # With auto_failover=False and local_vault ON, permission prompt proposes local_vault:0 first
    model_router.clear_all()
    vault["providers"]["local_vault"]["enabled"] = True
    vault["auto_failover"] = False
    with pytest.raises(FailoverPermissionRequiredError) as manual_exc:
        with llm.failover_policy_context(permission_gated=True, auto_failover=False, task_type="qa", vault=vault):
            llm.generate("Hello", Settings(gemini_api_key="cloud-upload-secret-1111", llm_provider="auto"))
    assert manual_exc.value.available_backup_slot == "local_vault:0"


def test_fast_edge_token_budget_compaction_caps_qa_and_interview_prompts():
    sess = _FakeVaultSession()
    vault = _configure_three_tier_vault(sess)
    core_config._runtime_provider_vault = vault

    budget = llm.token_budget_for_task("qa", vault=vault, settings=Settings())
    assert budget["compact"] is True
    assert budget["max_chunks"] == 6
    assert budget["max_context_chars"] == 10000

    # Build a synthetic index with 10 huge chunks (3000 chars each = 30,000 chars uncompacted)
    records = [
        {
            "chunk_id": i,
            "file_id": "doc-huge",
            "title": "architecture.pdf",
            "number": str(i),
            "start": float(i),
            "end": float(i + 1),
            "text": ("Distributed transaction consensus and sharding detail. " * 55).strip(),
            "source_type": "pdf",
            "locator": {"kind": "page", "page": i + 1},
        }
        for i in range(10)
    ]
    embeddings = np.ones((10, 4), dtype=np.float32)
    index = Index(records=records, embeddings=embeddings)
    seen_prompts: list[str] = []

    res = answering.answer_question(
        "Explain sharding consensus",
        index,
        Settings(top_k=10, min_score=0.0, llm_provider="auto"),
        embed_query_fn=lambda _q, _s: np.ones(4, dtype=np.float32),
        generate_fn=lambda p, _s: seen_prompts.append(p) or "Sharding uses consensus [1].",
        history=[{"role": "user", "content": f"Turn {i}"} for i in range(8)],
    )
    assert res.grounded is True
    assert len(seen_prompts) == 1
    assert len(seen_prompts[0]) < 12000

    fake_doc = SimpleNamespace(file_id="doc-huge", name="architecture.pdf")
    fake_chunks = [
        SimpleNamespace(
            file_id="doc-huge",
            title="architecture.pdf",
            source_type="pdf",
            number=str(i),
            start=0.0,
            end=0.0,
            locator={"kind": "page", "page": i + 1},
            text=("Microservice retry backoff circuit breaker telemetry pattern. " * 45).strip(),
        )
        for i in range(12)
    ]
    monkeypatch_orig = interview._load_document_chunks
    interview._load_document_chunks = lambda *_a, **_kw: fake_chunks
    try:
        seen_jd_prompts: list[str] = []
        jd_res = interview.generate_jd_questions(
            sess,
            fake_doc,
            jd_text="Need distributed backend architect. " * 250,
            settings=Settings(llm_provider="auto"),
            generate_json_fn=lambda p, _s, **_kw: seen_jd_prompts.append(p) or {
                "role_title": "Backend Architect",
                "summary": "Strong match.",
                "matched_skills": ["Circuit Breakers"],
                "skill_gaps": [],
                "questions": [{"question": "How do circuit breakers fail closed?", "requirement_matched": "Resilience", "match_status": "matched", "model_answer": "Trip threshold [1].", "difficulty": "Medium", "ref": 1}],
            },
        )
        assert jd_res["role_title"] == "Backend Architect"
        assert len(seen_jd_prompts[0]) < 15500
    finally:
        interview._load_document_chunks = monkeypatch_orig
