"""Unit tests for the Smart Study & Interview Prep Engine (JSON generation & normalization)."""
from types import SimpleNamespace

import pytest
import requests

from app.core.config import Settings
from app.services import gemini, llm, ollama
from app.services.prompts import parse_json_response
from app.services.study_kit import (
    build_study_kit_prompt,
    build_viva_eval_prompt,
    evaluate_viva_answer,
    extract_weak_spots,
    generate_study_kit_from_chunks,
    generate_weak_spot_drill,
    normalize_study_kit,
    normalize_viva_evaluation,
    normalize_weak_spot_drill,
    select_study_chunks,
)


def _chunk(idx: int, text: str, page: int = 1):
    return SimpleNamespace(
        id=idx,
        title="algorithms.pdf",
        number="algorithms.pdf",
        file_id="f" * 32,
        start=0.0,
        end=0.0,
        source_type="pdf",
        locator={"page_start": page, "page_end": page},
        text=text,
    )


def test_default_temperature_is_015():
    assert Settings().llm_temperature == 0.15


@pytest.mark.parametrize("progress", [None, {"missed_mcqs": 42}, {"missed_mcqs": ["deleted"], "review_card_ids": 7}])
def test_drill_missing_or_corrupt_progress_does_not_call_provider(progress):
    from app.services.study_kit import generate_weak_spot_drill
    doc = SimpleNamespace(name="notes", extra_metadata={"study_progress": progress})
    result = generate_weak_spot_drill(None, doc, Settings(), generate_json_fn=lambda *a, **k: pytest.fail("unexpected provider call"))
    assert result["has_weak_spots"] is False


def test_progress_deduplicates_clears_and_preserves_aliases(monkeypatch):
    from app.api import main as api
    doc = SimpleNamespace(file_id="doc", extra_metadata=None)
    monkeypatch.setattr(api, "_owned_document", lambda *a, **k: doc)
    session = SimpleNamespace(commit=lambda: None)
    api.update_study_progress("doc", api.StudyProgressUpdate(missed_mcqs=["a", "a"], review_card_ids=["c", "c"]), None, session)
    progress = doc.extra_metadata["study_progress"]
    assert progress["missed_mcqs"] == ["a"]
    assert progress["review_card_ids"] == progress["needs_review_cards"] == ["c"]
    api.update_study_progress("doc", api.StudyProgressUpdate(missed_mcqs=[]), None, session)
    assert doc.extra_metadata["study_progress"]["missed_mcqs"] == []


def test_drill_endpoint_provider_failure_is_503(monkeypatch):
    from app.api import main as api
    from fastapi import HTTPException
    monkeypatch.setattr(api, "_owned_document", lambda *a, **k: SimpleNamespace())
    def fail(*a, **k):
        raise ollama.OllamaError("timeout")
    monkeypatch.setattr(api, "generate_weak_spot_drill", fail)
    with pytest.raises(HTTPException) as exc:
        api.weak_spot_drill("doc", None, None, Settings())
    assert exc.value.status_code == 503


def test_parse_json_response_strips_markdown_fences():
    raw = '```json\n{"summary": {"overview": "ok"}, "mcqs": []}\n```'
    parsed = parse_json_response(raw, "Gemini", gemini.GeminiError)
    assert parsed["summary"]["overview"] == "ok"


def test_gemini_generate_json_uses_response_mime_type(monkeypatch):
    captured = {}

    def fake_post(settings, path, payload):
        captured["path"] = path
        captured["payload"] = payload
        return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

    monkeypatch.setattr(gemini, "_post", fake_post)
    s = Settings(gemini_api_key="k", gemini_model="gemini-2.5-flash")
    out = gemini.generate_json("<system_rules>Strict</system_rules>\nMake JSON", s)
    assert out == {"ok": True}
    gen_cfg = captured["payload"]["generationConfig"]
    assert gen_cfg["responseMimeType"] == "application/json"
    assert gen_cfg["temperature"] == 0.15


def test_ollama_generate_json_uses_json_format(monkeypatch):
    captured = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"response": '{"cards": [1, 2]}'}

        def raise_for_status(self):
            pass

    def fake_post(url, json, timeout):
        captured["payload"] = json
        return FakeResp()

    monkeypatch.setattr(requests, "post", fake_post)
    out = ollama.generate_json("Make JSON", Settings())
    assert out == {"cards": [1, 2]}
    assert captured["payload"]["format"] == "json"
    assert captured["payload"]["options"]["temperature"] == 0.15


def test_select_study_chunks_samples_evenly():
    chunks = [_chunk(i, f"Chunk {i} content") for i in range(50)]
    picked = select_study_chunks(chunks, max_chunks=10)
    assert len(picked) == 10
    assert picked[0].id == 0 and picked[-1].id == 49


def test_normalize_and_generate_study_kit_resolves_real_citations():
    chunks = [_chunk(1, "Binary search runs in O(log n) on sorted arrays.", page=4)]
    raw_kit = {
        "summary": {
            "overview": "Covers binary search complexity.",
            "key_takeaways": ["Requires sorted input", "O(log n) worst-case time"],
            "definitions": [{"term": "Binary Search", "definition": "Halves search space", "ref": 1}],
            "highlights": ["T(n) = T(n/2) + O(1)"],
        },
        "mcqs": [{
            "question": "What is the time complexity of binary search?",
            "options": ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            "correct_index": 1,
            "explanation": "Each step halves the array.",
            "difficulty": "Easy",
            "ref": 99,  # invalid ref should safely resolve to valid chunk citation
        }],
        "flashcards": [{"front": "Binary search precondition?", "back": "Sorted array", "tag": "Concept", "ref": 1}],
        "viva_questions": [{
            "question": "Why must the array be sorted?",
            "model_answer": "Comparison with midpoint only discards half if ordered.",
            "difficulty": "Medium",
            "category": "Concept",
            "ref": 1,
        }],
        "suggested_questions": ["Compare binary search and hash lookup."],
    }

    kit = generate_study_kit_from_chunks(
        "algorithms.pdf",
        chunks,
        Settings(gemini_api_key="k", gemini_model="gemini-3.8-flash"),
        generate_json_fn=lambda _p, _s, **_kw: raw_kit,
    )
    assert kit["provider"] == "gemini"
    assert kit["mcqs"][0]["citation"]["locator_label"] == "p. 4"
    assert kit["flashcards"][0]["id"] == "card-1"
    assert kit["viva_questions"][0]["id"] == "viva-1"
    assert kit["summary"]["definitions"][0]["citation"]["file_id"] == "f" * 32


def test_evaluate_viva_answer_enforces_temp_015_and_normalizes_scorecard():
    doc = SimpleNamespace(file_id="f" * 32, name="algorithms.pdf")
    seen_settings = []

    def fake_gen_json(prompt, settings, **_kw):
        seen_settings.append(settings)
        assert "<user_answer>" in prompt and "sorted" in prompt
        return {
            "score": 14,  # clamped to 10
            "verdict": "strong",
            "strengths": ["Mentioned sorted precondition"],
            "missed_points": ["Did not state O(log n) worst-case bound"],
            "improved_answer": "Binary search requires a sorted array and runs in O(log n) [1] and [99].",
        }

    result = evaluate_viva_answer(
        None,
        doc,
        question="Why must input be sorted?",
        model_answer="Binary search discards half the search space each step.",
        user_answer="Because it needs sorted data to cut in half.",
        citations=[{"ref": 1, "title": "algorithms.pdf", "file_id": "f" * 32, "source_type": "pdf", "locator_label": "p. 4"}],
        settings=Settings(gemini_api_key="k", llm_temperature=0.8),
        generate_json_fn=fake_gen_json,
    )
    assert seen_settings[0].llm_temperature == 0.15
    assert result["score"] == 10
    assert result["verdict"] == "Strong"
    assert result["strengths"] == ["Mentioned sorted precondition"]
    assert result["missed_points"] == ["Did not state O(log n) worst-case bound"]
    assert "[99]" not in result["improved_answer"] and "[1]" in result["improved_answer"]
    assert result["citations"][0]["locator_label"] == "p. 4"


def test_normalize_viva_evaluation_derives_verdict_from_score():
    ref_map = {1: {"ref": 1, "title": "doc.pdf", "file_id": "f1", "source_type": "pdf", "locator_label": "p. 2"}}
    low = normalize_viva_evaluation({"score": 2, "verdict": "invalid"}, ref_map, "Fallback answer.")
    assert low["score"] == 2 and low["verdict"] == "Needs Work"
    assert low["citations"][0]["ref"] == 1 and "[1]" in low["improved_answer"]
    mid = normalize_viva_evaluation({"score": 6, "verdict": ""}, ref_map, "Fallback answer.")
    assert mid["verdict"] == "Partial"


def test_viva_evaluate_endpoint_validation_and_progress_persistence(monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    import uuid
    from app.api import main as api_main

    doc = SimpleNamespace(file_id="doc-1", owner_id=uuid.uuid4(), name="notes.pdf", extra_metadata={})
    user = SimpleNamespace(id=doc.owner_id, is_admin=False)
    commits = []
    audits = []
    session = SimpleNamespace(commit=lambda: commits.append(True))

    monkeypatch.setattr(api_main, "_owned_document", lambda _s, _fid, _u, **_kw: doc)
    monkeypatch.setattr(api_main, "record_audit", lambda _s, **kw: audits.append(kw))
    monkeypatch.setattr(
        api_main,
        "evaluate_viva_answer",
        lambda *_a, **_kw: {
            "score": 8,
            "verdict": "Strong",
            "strengths": ["Clear explanation"],
            "missed_points": [],
            "improved_answer": "Precise answer [1].",
            "citations": [{"ref": 1, "title": "notes.pdf", "file_id": "doc-1", "locator_label": "p. 1"}],
        },
    )

    with pytest.raises(fastapi.HTTPException) as empty_err:
        api_main.evaluate_viva(
            "doc-1",
            api_main.VivaEvaluateRequest(question="Q?", model_answer="A", user_answer="   "),
            user,
            session,
            Settings(),
        )
    assert empty_err.value.status_code == 422

    with pytest.raises(fastapi.HTTPException) as no_key_err:
        api_main.evaluate_viva(
            "doc-1",
            api_main.VivaEvaluateRequest(question="Q?", model_answer="A", user_answer="My answer", mode="gemini"),
            user,
            session,
            Settings(gemini_api_key=None),
        )
    assert no_key_err.value.status_code == 400

    res = api_main.evaluate_viva(
        "doc-1",
        api_main.VivaEvaluateRequest(
            question="Q?", model_answer="A", user_answer="My answer", question_id="viva-1", mode="ollama"
        ),
        user,
        session,
        Settings(),
    )
    assert res["score"] == 8 and res["verdict"] == "Strong"
    assert res["progress"]["viva_scores"]["viva-1"] == {"score": 8, "verdict": "Strong"}
    assert doc.extra_metadata["study_progress"]["viva_scores"]["viva-1"]["score"] == 8
    assert commits == [True] and audits[0]["action"] == "viva.evaluated"


def test_extract_weak_spots_gathers_missed_mcqs_review_cards_and_low_viva():
    kit = {
        "mcqs": [
            {"id": "mcq-1", "question": "What is CAP theorem?", "explanation": "Consistency, Availability, Partition tolerance."},
            {"id": "mcq-2", "question": "What is B-Tree height?", "explanation": "Logarithmic."},
        ],
        "flashcards": [
            {"id": "card-1", "front": "Raft leader election", "back": "Uses randomized timeouts."},
            {"id": "card-2", "front": "Mastered card", "back": "Skip me."},
        ],
        "viva_questions": [
            {"id": "viva-1", "question": "Explain two-phase commit blocking.", "model_answer": "Coordinator crash blocks cohorts."},
            {"id": "viva-2", "question": "Easy viva", "model_answer": "High score."},
        ],
    }
    progress = {
        "missed_mcqs": ["mcq-1"],
        "needs_review_cards": ["card-1"],
        "viva_scores": {
            "viva-1": {"score": 4, "verdict": "Needs Work"},
            "viva-2": {"score": 9, "verdict": "Strong"},
        },
    }
    out = extract_weak_spots(kit, progress)
    kinds = [item["kind"] for item in out["items"]]
    assert kinds == ["mcq", "flashcard", "viva"]
    assert "What is CAP theorem?" in out["weak_topics"]
    assert "Raft leader election" in out["weak_topics"]
    assert "Explain two-phase commit blocking." in out["weak_topics"]
    assert "Easy viva" not in out["weak_topics"]


def test_generate_weak_spot_drill_empty_and_malformed_json_safe():
    empty_doc = SimpleNamespace(file_id="doc-empty", name="empty.pdf", extra_metadata={})
    empty_res = generate_weak_spot_drill(
        None,
        empty_doc,
        Settings(),
        generate_json_fn=lambda *_a, **_kw: pytest.fail("LLM should not run when no weak spots exist"),
    )
    assert empty_res["has_weak_spots"] is False
    assert empty_res["mcqs"] == [] and empty_res["flashcards"] == []

    weak_doc = SimpleNamespace(
        file_id="doc-weak",
        name="systems.pdf",
        extra_metadata={
            "study_kit": {"mcqs": [{"id": "mcq-1", "question": "Explain Paxos quorums", "explanation": "Majority overlap"}]},
            "study_progress": {"missed_mcqs": ["mcq-1"]},
        },
    )
    seen_temps = []

    def malformed_json(_prompt, settings, **_kw):
        seen_temps.append(settings.llm_temperature)
        return {
            "weak_topics": None,
            "mcqs": [
                "not-a-dict",
                {
                    "question": "Why must Paxos quorums intersect?",
                    "options": ["So at least one acceptor sees prior chosen values", "To skip Phase 1"],
                    "correct_index": 5,  # out of range -> clamped cleanly
                    "ref": 99,  # invalid ref -> resolved safely
                },
            ],
            "flashcards": [
                {"front": "Paxos quorum property", "back": "Any two majorities intersect.", "ref": 1},
            ],
        }

    drill = generate_weak_spot_drill(None, weak_doc, Settings(llm_temperature=0.7), generate_json_fn=malformed_json)
    assert seen_temps == [0.15]
    assert drill["has_weak_spots"] is True
    assert drill["weak_topics"] == ["Explain Paxos quorums"]
    assert len(drill["mcqs"]) == 1 and len(drill["mcqs"][0]["options"]) == 4
    assert drill["mcqs"][0]["correct_index"] == 3
    assert drill["mcqs"][0]["citation"]["title"] == "systems.pdf"
    assert len(drill["flashcards"]) == 1 and drill["citations"]


def test_weak_spot_drill_endpoint_validation_and_audit(monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    import uuid
    from app.api import main as api_main

    doc = SimpleNamespace(file_id="doc-1", owner_id=uuid.uuid4(), name="notes.pdf", extra_metadata={})
    user = SimpleNamespace(id=doc.owner_id, is_admin=False)
    commits = []
    audits = []
    locks = []
    session = SimpleNamespace(commit=lambda: commits.append(True))

    def fake_owned(_s, _fid, _u, *, lock=False):
        locks.append(lock)
        return doc

    monkeypatch.setattr(api_main, "_owned_document", fake_owned)
    monkeypatch.setattr(api_main, "record_audit", lambda _s, **kw: audits.append(kw))
    monkeypatch.setattr(
        api_main,
        "generate_weak_spot_drill",
        lambda *_a, **_kw: {
            "has_weak_spots": True,
            "weak_topics": ["Topic A"],
            "mcqs": [{"id": "drill-mcq-1"}],
            "flashcards": [{"id": "drill-card-1"}],
            "citations": [],
        },
    )

    with pytest.raises(fastapi.HTTPException) as no_key_err:
        api_main.weak_spot_drill(
            "doc-1",
            user,
            session,
            Settings(gemini_api_key=None),
            api_main.WeakSpotDrillRequest(mode="gemini"),
        )
    assert no_key_err.value.status_code == 400

    res = api_main.weak_spot_drill(
        "doc-1",
        user,
        session,
        Settings(),
        api_main.WeakSpotDrillRequest(mode="ollama"),
    )
    assert locks == [True, True]
    assert res["has_weak_spots"] is True
    assert commits == [True]
    assert audits[-1]["action"] == "study_kit.weak_spot_drill"
    assert audits[-1]["metadata"] == {"has_weak_spots": True, "mcq_count": 1, "flashcard_count": 1}
