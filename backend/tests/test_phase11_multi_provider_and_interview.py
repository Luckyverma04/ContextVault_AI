"""Tests for Phase 11:
- Multi-provider & multi-key encrypted vault + smart task routing
- Zero blind auto-retry & permission-based failover (`LIMIT_REACHED_PERMISSION_REQUIRED`)
- File-first default uploads + explicit `Allow Video Upload` toggle
- Multi-language engine (`auto`, `english`, `hinglish`, `hindi`)
- AI Audio Interviewer (Resume tech extraction + turn evaluation + STT) & JD Question Engine + Ask Inside
"""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
import uuid

from fastapi import HTTPException
import pytest

from app import secrets
from app.api import main as api_main
from app.core import config as core_config
from app.core.config import Settings, load_provider_vault, save_provider_vault
from app.db.models import Document, SystemSetting
from app.ingestion.detect import validate_upload_extension
from app.services import answering, gemini, interview, llm, model_router, openai_compat, prompts, study_kit
from app.services.model_router import FailoverPermissionRequiredError


class _FakeVaultSession:
    def __init__(self) -> None:
        self.store: dict[str, SystemSetting] = {}
        self.added: list[object] = []

    def get(self, model, key, **_kw):
        if model is SystemSetting:
            return self.store.get(key)
        return None

    def add(self, obj) -> None:
        if isinstance(obj, SystemSetting):
            self.store[obj.key] = obj
        else:
            self.added.append(obj)

    def delete(self, obj) -> None:
        if isinstance(obj, SystemSetting):
            self.store.pop(obj.key, None)

    def commit(self) -> None:
        pass


class _FakeResp:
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
def _isolated_router():
    orig_key = os.environ.get("GEMINI_API_KEY")
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)
    yield
    if orig_key is None:
        os.environ.pop("GEMINI_API_KEY", None)
    else:
        os.environ["GEMINI_API_KEY"] = orig_key
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    model_router.clear_all()
    model_router.set_fake_faults(None)


# ---------------------------------------------------------------------------
# 1. Multi-provider encrypted vault & smart task routing
# ---------------------------------------------------------------------------


def test_multi_provider_encrypted_vault_and_smart_task_routing():
    sess = _FakeVaultSession()
    vault = load_provider_vault(sess, Settings())
    vault["providers"]["cloud_primary"]["enabled"] = True
    vault["providers"]["cloud_primary"]["keys"] = [
        {"id": "cloud_primary:0", "label": "Primary #1", "api_key": "key-primary-1111", "enabled": True},
        {"id": "cloud_primary:1", "label": "Primary #2", "api_key": "key-primary-2222", "enabled": True},
    ]
    vault["providers"]["fast_edge"]["enabled"] = True
    vault["providers"]["fast_edge"]["keys"] = [
        {"id": "fast_edge:0", "label": "Fast Edge #1", "api_key": "key-fast-edge-3333", "enabled": True},
    ]
    vault["providers"]["deep_neural"]["enabled"] = True
    vault["providers"]["deep_neural"]["keys"] = [
        {"id": "deep_neural:0", "label": "Deep Neural #1", "api_key": "key-deep-neural-4444", "enabled": True},
    ]

    saved = save_provider_vault(sess, vault)
    raw_stored = sess.store["provider_vault"].encrypted_value
    assert secrets.is_encrypted(raw_stored)
    assert "key-fast-edge-3333" not in raw_stored
    assert "key-deep-neural-4444" not in raw_stored

    # Smart routing (Pro 3-Tier Split):
    # - Tier B interactive tasks prefer fast_edge -> local_vault -> deep_neural (excluding cloud_primary upload quota)
    fast_slots = model_router.select_candidate_slots(saved, "fast_qa", mode="auto")
    assert fast_slots[0]["provider"] == "fast_edge"
    assert "cloud_primary" not in [s["provider"] for s in fast_slots]
    assert [s["provider"] for s in fast_slots[:3]] == ["fast_edge", "local_vault", "deep_neural"]

    # - Tier A upload/study_kit tasks route strictly to protected cloud_primary
    heavy_slots = model_router.select_candidate_slots(saved, "study_kit", mode="auto")
    assert [s["provider"] for s in heavy_slots] == ["cloud_primary", "cloud_primary"]

    # Local mode selects strictly local_vault
    local_slots = model_router.select_candidate_slots(saved, "fast_qa", mode="local")
    assert [s["provider"] for s in local_slots] == ["local_vault"]


def test_admin_multi_key_crud_and_whitelabel_payload(monkeypatch):
    sess = _FakeVaultSession()
    admin = SimpleNamespace(id=uuid.uuid4(), email="admin@example.com", is_active=True, is_admin=True)
    monkeypatch.setattr(api_main, "record_audit", lambda *_a, **_kw: None)

    updated = api_main.update_admin_ai_config(
        api_main.AdminAiConfigUpdateRequest(
            auto_failover=False,
            allow_video_default=False,
            provider_updates={
                "fast_edge": {"add_key": "edge-secret-key-9999", "add_key_label": "Edge Pool A"},
                "cloud_primary": {"add_key": "cloud-secret-key-1111", "add_key_label": "Cloud Key #1"},
            },
        ),
        admin,
        sess,
        Settings(gemini_api_key=None),
    )
    assert updated["cloud_configured"] is True
    assert updated["auto_failover"] is False
    assert updated["allow_video_default"] is False
    serialized = json.dumps(updated).lower()
    for forbidden in ("gemini", "groq", "openrouter", "deepseek", "ollama", "edge-secret-key-9999"):
        assert forbidden not in serialized


# ---------------------------------------------------------------------------
# 2. Zero blind auto-retry + Permission-based failover
# ---------------------------------------------------------------------------


def test_zero_blind_retry_and_permission_based_failover(monkeypatch):
    sess = _FakeVaultSession()
    vault = load_provider_vault(sess, Settings())
    vault["auto_failover"] = False
    vault["providers"]["cloud_primary"]["enabled"] = True
    vault["providers"]["cloud_primary"]["keys"] = [
        {"id": "cloud_primary:0", "label": "Turbo Cloud Key #1", "api_key": "cloud-key-111111", "enabled": True},
        {"id": "cloud_primary:1", "label": "Turbo Cloud Key #2", "api_key": "cloud-key-222222", "enabled": True},
    ]
    vault["providers"]["fast_edge"]["enabled"] = True
    vault["providers"]["fast_edge"]["keys"] = [
        {"id": "fast_edge:0", "label": "Fast Edge #1", "api_key": "edge-key-333333", "enabled": True},
    ]

    calls: list[str] = []

    def fake_post(url, headers=None, json=None, **_kw):
        key_used = (headers or {}).get("x-goog-api-key") or (headers or {}).get("Authorization") or ""
        calls.append(key_used)
        if "cloud-key-111111" in key_used:
            return _FakeResp(429, {"error": {"message": "Rate limit per minute", "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "45s"}]}})
        return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "Recovered cleanly on Key #2."}]}}]})

    monkeypatch.setattr(gemini.requests, "post", fake_post)
    monkeypatch.setattr(openai_compat.requests, "post", fake_post)
    s = Settings(gemini_api_key="cloud-key-111111", llm_provider="cloud")

    # Default policy (auto_failover=False, approved_fallback=False): hits Key #1 ONCE and asks permission
    with pytest.raises(FailoverPermissionRequiredError) as perm_exc:
        with llm.failover_policy_context(permission_gated=True, auto_failover=False, approved_fallback=False, task_type="study_kit", vault=vault):
            llm.generate("Summarize", s)

    assert len(calls) == 1  # Zero blind retry loop!
    assert perm_exc.value.code == "LIMIT_REACHED_PERMISSION_REQUIRED"
    assert perm_exc.value.status_code == 429
    assert perm_exc.value.available_backup_slot == "cloud_primary:1"
    assert perm_exc.value.backup_label == "Turbo Cloud Key #2"
    assert model_router.slot_resting_until("cloud_primary:0") > 0

    # Exception handler serializes exact JSON payload for the UI
    resp = asyncio.run(api_main._failover_permission_handler(SimpleNamespace(), perm_exc.value))
    body = json.loads(resp.body.decode("utf-8"))
    assert body["code"] == "LIMIT_REACHED_PERMISSION_REQUIRED"
    assert body["available_backup_slot"] == "cloud_primary:1"

    # Clicking [Switch & Retry] passes approved_fallback=True -> executes ONCE on Key #2 and succeeds
    with llm.failover_policy_context(
        permission_gated=True,
        auto_failover=False,
        approved_fallback=True,
        target_slot_id=perm_exc.value.available_backup_slot,
        task_type="study_kit",
        vault=vault,
    ):
        ok_text = llm.generate("Summarize", s)
    assert ok_text == "Recovered cleanly on Key #2."
    assert len(calls) == 2

    # When auto_failover=True, switches immediately across providers without asking
    model_router.clear_all()
    calls.clear()
    with llm.failover_policy_context(permission_gated=True, auto_failover=True, task_type="study_kit", vault=vault):
        auto_text = llm.generate("Summarize", s)
    assert auto_text == "Recovered cleanly on Key #2."
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# 3. File-first uploads & Gated video toggle
# ---------------------------------------------------------------------------


def test_file_first_upload_gate_and_video_opt_in(monkeypatch):
    for good in ("resume.pdf", "notes.docx", "brief.md", "data.csv", "sheet.xlsx", "spec.json", "draft.rtf"):
        validate_upload_extension(good, allow_video=False)

    with pytest.raises(ValueError, match="Video & media uploads are disabled by default"):
        validate_upload_extension("lecture.mp4", allow_video=False)
    validate_upload_extension("lecture.mp4", allow_video=True)

    user = SimpleNamespace(id=uuid.uuid4(), email="u@example.com", is_admin=False)
    sess = _FakeVaultSession()
    monkeypatch.setattr(api_main, "create_object_store", lambda _s: SimpleNamespace(start_multipart=lambda *_a, **_kw: SimpleNamespace(upload_id="up-1")))

    # Endpoint blocks .mp4 by default
    with pytest.raises(HTTPException) as blocked:
        api_main.create_upload_job(
            api_main.UploadCreateRequest(filename="demo.mp4", size_bytes=1024),
            user,
            sess,
            Settings(),
        )
    assert blocked.value.status_code == 400
    assert "Allow Video Upload" in blocked.value.detail

    # Endpoint allows .mp4 when allow_video_upload=True
    allowed = api_main.create_upload_job(
        api_main.UploadCreateRequest(filename="demo.mp4", size_bytes=1024, allow_video_upload=True),
        user,
        sess,
        Settings(),
    )
    assert allowed["name"] == "demo.mp4"


# ---------------------------------------------------------------------------
# 4. Multi-language engine, Audio Interviewer, JD Engine & Ask Inside
# ---------------------------------------------------------------------------


def test_multilanguage_instructions_and_prompts():
    assert prompts.normalize_language("Hinglish") == "hinglish"
    assert prompts.normalize_language("hi") == "hindi"
    assert "Hinglish" in prompts.language_instruction("hinglish")
    assert "Devanagari" in prompts.language_instruction("hindi")

    chunk = SimpleNamespace(id=1, file_id="f1", title="resume.pdf", text="Built FastAPI and PostgreSQL RAG pipelines.", start=0.0, end=0.0, source_type="pdf", locator={"page_start": 1}, number="01")
    sk_prompt, _ = study_kit.build_study_kit_prompt("resume.pdf", [chunk], language="hinglish")
    assert "Hinglish" in sk_prompt
    qa_prompt = answering.build_prompt("What stack?", [SimpleNamespace(score=0.9, record={"title": "resume.pdf", "number": "01", "start": 0.0, "end": 0.0, "source_type": "pdf", "text": chunk.text, "file_id": "f1", "locator": {"page_start": 1}})], language="hindi")
    assert "Devanagari" in qa_prompt


def test_audio_interviewer_tech_extraction_turns_and_stt(monkeypatch):
    doc = SimpleNamespace(file_id="doc-res", name="candidate_resume.pdf", source_type="pdf", extra_metadata={})
    chunks = [
        SimpleNamespace(id=1, file_id="doc-res", title="candidate_resume.pdf", text="Senior Engineer skilled in Python, TypeScript, SQL, FastAPI, React, PostgreSQL, and Docker.", start=0.0, end=0.0, source_type="pdf", locator={"page_start": 1}, number="01"),
    ]
    monkeypatch.setattr(interview, "_load_document_chunks", lambda *_a, **_kw: chunks)

    profile = interview.extract_tech_profile(SimpleNamespace(), doc)
    assert "Python" in profile["languages"]
    assert "TypeScript" in profile["languages"]
    assert "FastAPI" in profile["frameworks"]
    assert "React" in profile["frameworks"]

    started = interview.start_audio_interview(
        SimpleNamespace(),
        doc,
        tech_tags=["Python", "FastAPI"],
        difficulty="Hard",
        language="hinglish",
        settings=Settings(),
        generate_json_fn=lambda prompt, *_a, **_kw: {
            "question": "Aapne FastAPI mein async connections kaise scale kiye?",
            "focus_tag": "FastAPI",
            "expected_points": ["Connection pooling", "Non-blocking I/O"],
            "interviewer_note": "Focus on DB pool settings.",
            "ref": 1,
        },
    )
    assert started["focus_tag"] == "FastAPI"
    assert started["citation"]["title"] == "candidate_resume.pdf"

    turn = interview.evaluate_audio_interview_turn(
        SimpleNamespace(),
        doc,
        question=started["question"],
        expected_points=started["expected_points"],
        user_answer="I configured SQLAlchemy pool size and timeouts so DB sessions release early before streaming.",
        tech_tags=["Python", "FastAPI"],
        settings=Settings(),
        generate_json_fn=lambda *_a, **_kw: {
            "score": 8,
            "verdict": "Strong",
            "strengths": ["Proper session release before streaming"],
            "missed_points": [],
            "improved_answer": "Great answer referencing pool size and early release [1].",
            "next_question": "How would you handle downstream rate limits cleanly?",
            "next_focus_tag": "Resilience",
            "next_expected_points": ["Cooldowns", "Permission failover"],
            "ref": 1,
        },
    )
    assert turn["score"] == 8
    assert turn["verdict"] == "Strong"
    assert turn["next_focus_tag"] == "Resilience"

    # Server STT routes to Fast Edge slot when configured
    vault = load_provider_vault(None, Settings())
    vault["providers"]["fast_edge"]["enabled"] = True
    vault["providers"]["fast_edge"]["keys"] = [{"id": "fast_edge:0", "label": "Edge #1", "api_key": "edge-stt-123456", "enabled": True}]
    core_config._runtime_provider_vault = vault
    monkeypatch.setattr(openai_compat, "transcribe_audio", lambda *_a, **_kw: "Transcribed voice response")
    stt = interview.transcribe_interview_audio(b"audio-bytes", "ans.webm", settings=Settings())
    assert stt["text"] == "Transcribed voice response"


def test_jd_question_engine_and_ask_inside(monkeypatch):
    doc = SimpleNamespace(file_id="doc-res", name="resume.pdf", source_type="pdf", extra_metadata={})
    chunks = [
        SimpleNamespace(id=1, file_id="doc-res", title="resume.pdf", text="Built Python REST APIs with PostgreSQL and pgvector semantic search.", start=0.0, end=0.0, source_type="pdf", locator={"page_start": 2}, number="01"),
    ]
    monkeypatch.setattr(interview, "_load_document_chunks", lambda *_a, **_kw: chunks)

    jd_res = interview.generate_jd_questions(
        SimpleNamespace(),
        doc,
        jd_text="Looking for Backend Engineer with Python, PostgreSQL, and Kubernetes experience.",
        difficulty="Medium",
        language="english",
        settings=Settings(),
        generate_json_fn=lambda *_a, **_kw: {
            "role_title": "Backend Engineer",
            "summary": "Matches Python & PostgreSQL; gap in Kubernetes orchestration.",
            "matched_skills": ["Python", "PostgreSQL"],
            "skill_gaps": ["Kubernetes"],
            "questions": [
                {
                    "question": "How did you tune pgvector semantic search?",
                    "requirement_matched": "PostgreSQL",
                    "match_status": "matched",
                    "model_answer": "Used HNSW index with cosine distance [1].",
                    "difficulty": "Medium",
                    "ref": 1,
                }
            ],
        },
    )
    assert jd_res["role_title"] == "Backend Engineer"
    assert "Kubernetes" in jd_res["skill_gaps"]
    assert jd_res["questions"][0]["match_status"] == "matched"
    assert jd_res["questions"][0]["citation"]["locator_label"] == "p. 2"

    inside = interview.ask_inside_question(
        SimpleNamespace(),
        doc,
        context_type="JD interview question",
        question_text="How did you tune pgvector semantic search?",
        user_follow_up="Explain HNSW parameters simpler",
        model_answer="Used HNSW index [1].",
        settings=Settings(),
        generate_json_fn=lambda *_a, **_kw: {
            "answer": "HNSW builds layered proximity graphs so cosine queries stay fast [1].",
            "suggested_follow_ups": ["Compare HNSW vs IVFFlat", "Show SQL index syntax"],
        },
    )
    assert "[1]" in inside["answer"]
    assert len(inside["citations"]) == 1
    assert len(inside["suggested_follow_ups"]) == 2


def test_vault_survives_simulated_restart_and_master_key_rotation(monkeypatch):
    sess = _FakeVaultSession()
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost/contextvault")
    monkeypatch.delenv("VAULT_MASTER_KEY", raising=False)
    monkeypatch.delenv("SECRETS_KEY", raising=False)

    admin = SimpleNamespace(id=uuid.uuid4(), email="admin@example.com", is_active=True, is_admin=True)
    member = SimpleNamespace(id=uuid.uuid4(), email="member@example.com", is_active=True, is_admin=False)
    monkeypatch.setattr(api_main, "record_audit", lambda *_a, **_kw: None)

    saved = api_main.update_admin_ai_config(
        api_main.AdminAiConfigUpdateRequest(
            cloud_api_key="AIzaSy-persistent-restart-1234",
            provider_updates={"fast_edge": {"add_key": "edge-persistent-5678", "add_key_label": "Edge #1"}},
        ),
        admin,
        sess,
        Settings(gemini_api_key=None),
    )
    assert saved["vault_persisted"] is True
    assert "Survives Restarts" in saved["vault_status_label"]

    # Simulate process restart + user session logout + VAULT_MASTER_KEY newly introduced while DATABASE_URL encrypted DB rows
    core_config._runtime_cloud_api_key = None
    core_config._runtime_provider_vault = None
    os.environ.pop("GEMINI_API_KEY", None)
    monkeypatch.setenv("VAULT_MASTER_KEY", "newly-rotated-master-key")

    health = api_main.health_check(sess, Settings(gemini_api_key=None))
    assert health["ok"] is True
    assert health["cloud_configured"] is True
    assert health["vault_persisted"] is True

    sys_cfg = api_main.get_ai_config(member, sess, Settings(gemini_api_key=None))
    assert sys_cfg["cloud_configured"] is True
    assert sys_cfg["vault_persisted"] is True

    resolved = api_main._resolve_gen_settings(Settings(gemini_api_key=None), "cloud", sess)
    assert resolved.gemini_api_key == "AIzaSy-persistent-restart-1234"


def test_connected_prefetch_and_eval_only_audio_turn(monkeypatch):
    doc = SimpleNamespace(file_id="doc-res", name="resume.pdf", source_type="pdf", extra_metadata={})
    chunks = [
        SimpleNamespace(id=1, file_id="doc-res", title="resume.pdf", text="Architected FastAPI SSE streaming with Redis rate limiting.", start=0.0, end=0.0, source_type="pdf", locator={"page_start": 1}, number="01"),
    ]
    monkeypatch.setattr(interview, "_load_document_chunks", lambda *_a, **_kw: chunks)

    seen_prompts: list[str] = []

    def fake_gen(prompt, *_a, **_kw):
        seen_prompts.append(prompt)
        return {
            "question": "Since you mentioned Redis sliding windows, how do you handle fail-open vs fail-closed if Redis drops?",
            "focus_tag": "Redis",
            "expected_points": ["Fail-open policy", "Local fallback limiter", "Alerting"],
            "interviewer_note": "Discuss availability vs strict enforcement.",
            "connection_rationale": "Building on your Redis sliding-window answer (Strong)",
            "ref": 1,
        }

    prefetched = interview.prefetch_next_audio_question(
        SimpleNamespace(),
        doc,
        current_question="How did you rate-limit your FastAPI gateway?",
        last_user_answer="I used a Redis sliding window script.",
        last_verdict="Strong",
        tech_tags=["Python", "Redis"],
        jd_text="Need resilient distributed rate limiting.",
        settings=Settings(),
        generate_json_fn=fake_gen,
    )
    assert "Redis sliding window" in seen_prompts[-1]
    assert "Strong" in seen_prompts[-1]
    assert prefetched["focus_tag"] == "Redis"
    assert "Redis sliding-window" in prefetched["connection_rationale"]

    eval_only_res = interview.evaluate_audio_interview_turn(
        SimpleNamespace(),
        doc,
        question="How did you rate-limit your FastAPI gateway?",
        user_answer="I used Redis sliding windows with atomic Lua scripts.",
        eval_only=True,
        settings=Settings(),
        generate_json_fn=lambda *_a, **_kw: {
            "score": 9,
            "verdict": "Strong",
            "strengths": ["Mentioned atomic Lua sliding windows"],
            "missed_points": [],
            "improved_answer": "Atomic Lua sliding windows prevent race conditions [1].",
            "connection_rationale": "Ready to advance deeper.",
        },
    )
    assert eval_only_res["score"] == 9
    assert eval_only_res["verdict"] == "Strong"
