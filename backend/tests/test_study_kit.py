"""Unit tests for the Smart Study & Interview Prep Engine (JSON generation & normalization)."""
from types import SimpleNamespace

import pytest
import requests

from app.core.config import Settings
from app.services import gemini, llm, ollama
from app.services.prompts import parse_json_response
from app.services.study_kit import (
    STUDY_DECK_SOURCE_TYPE,
    build_study_kit_prompt,
    build_viva_eval_prompt,
    evaluate_viva_answer,
    export_study_kit_anki_csv,
    export_study_kit_markdown,
    extract_weak_spots,
    generate_multi_doc_study_kit,
    generate_study_kit_from_chunks,
    generate_weak_spot_drill,
    normalize_study_kit,
    normalize_viva_evaluation,
    normalize_weak_spot_drill,
    select_multi_doc_chunks,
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


def test_study_batches_resume_after_provider_failure(monkeypatch):
    from app.services import study_kit as service
    chunks = [_chunk(i, f"text {i}") for i in range(32)]
    document = SimpleNamespace(file_id="doc", name="notes", extra_metadata={})
    session = SimpleNamespace(scalars=lambda stmt: chunks, commit=lambda: None)
    calls = []
    def generate(name, batch, settings, **kwargs):
        calls.append(batch[0].id)
        if len(calls) == 4:
            raise ollama.OllamaError("Cloud AI Engine quota reached")
        return {"summary": {"overview": str(batch[0].id), "definitions": [], "key_takeaways": [], "highlights": []}, "mcqs": [], "flashcards": [], "viva_questions": []}
    monkeypatch.setattr(service, "generate_study_kit_from_chunks", generate)
    with pytest.raises(ollama.OllamaError):
        service.generate_and_save_study_kit(session, document, Settings())
    assert document.extra_metadata["study_kit_checkpoint"]["resume_from_segment"] == 24
    kit = service.generate_and_save_study_kit(session, document, Settings())
    assert calls == [0, 8, 16, 24, 24]
    assert kit["summary"]["overview"] == "0\n\n8\n\n16\n\n24"
    assert "study_kit_checkpoint" not in document.extra_metadata


def test_single_chunk_context_overflow_splits_with_overlap(monkeypatch):
    from app.services import study_kit as service
    source = _chunk(1, "abcdefghij" * 900)
    document = SimpleNamespace(file_id="doc", name="notes", extra_metadata={})
    session = SimpleNamespace(scalars=lambda stmt: [source], commit=lambda: None)
    seen = []

    def generate(name, batch, settings, **kwargs):
        text = batch[0].text
        seen.append(text)
        if len(text) > 6000:
            raise ollama.OllamaError("context length exceeded")
        return {"summary": {"overview": text[:8], "definitions": [], "key_takeaways": [], "highlights": []},
                "mcqs": [], "flashcards": [], "viva_questions": []}

    monkeypatch.setattr(service, "generate_study_kit_from_chunks", generate)
    kit = service.generate_and_save_study_kit(session, document, Settings())
    assert len(seen) >= 3
    assert seen[0] == source.text
    assert any(seen[i][-500:] == seen[i + 1][:500] for i in range(1, len(seen) - 1))
    assert kit["summary"]["overview"]


def test_regenerate_force_restart_clears_saved_checkpoint(monkeypatch):
    from app.api import main as api
    document = SimpleNamespace(
        file_id="doc", name="notes", source_type="pdf",
        owner_id="owner", extra_metadata={
            "study_kit": {"old": True},
            "study_kit_checkpoint": {"resume_from_segment": 4},
            "study_kit_error": "old",
            "study_kit_status": "failed",
        },
    )
    class User:
        id = "owner"
        is_admin = False
    session = SimpleNamespace(commit=lambda: None)
    monkeypatch.setattr(api, "_owned_document", lambda *args, **kwargs: document)
    monkeypatch.setattr(api, "generate_and_save_study_kit", lambda *args, **kwargs: {"summary": {}, "mcqs": [], "flashcards": [], "viva_questions": []})
    result = api.regenerate_study_kit(
        "doc", api.StudyKitRegenerateRequest(force_restart=True), User(), session, Settings()
    )
    assert "study_kit_checkpoint" not in document.extra_metadata
    assert result["status"] == "ready"


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@"])
def test_export_csv_neutralizes_formulas_preserves_unicode(prefix):
    import csv, io
    from app.services.study_kit import export_study_kit_anki_csv
    rows = list(csv.reader(io.StringIO(export_study_kit_anki_csv("notes", {
        "flashcards": [{"front": prefix + 'नमस्ते,"x"', "back": 'line1\r\nline2', "tag": "concept"}]
    }))))
    assert rows[1][0] == "'" + prefix + 'नमस्ते,"x"'
    assert rows[1][1] == 'line1\nline2'


@pytest.mark.parametrize("kit", [None, {}])
def test_export_missing_kit_returns_conflict(monkeypatch, kit):
    from app.api import main as api
    from fastapi import HTTPException
    monkeypatch.setattr(api, "_owned_document", lambda *a, **k: SimpleNamespace(extra_metadata={"study_kit": kit}))
    with pytest.raises(HTTPException) as exc:
        api.export_study_kit("doc", None, None)
    assert exc.value.status_code == 409


def test_subject_deck_duplicate_ids_cannot_meet_minimum():
    from app.api import main as api
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc:
        api.create_study_deck(api.StudyDeckCreateRequest(title="Deck", file_ids=["a", "a"]), None, None, Settings())
    assert exc.value.status_code == 422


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

    def fake_owned(_s, _fid, _u, *, lock=False, **_kw):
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


def test_multi_doc_sampling_and_cross_document_citations():
    doc_a = SimpleNamespace(file_id="a" * 32, name="lecture1.pdf")
    doc_b = SimpleNamespace(file_id="b" * 32, name="lecture2.pdf")
    chunks_a = [
        SimpleNamespace(id=1 + i, title="lecture1.pdf", number="lecture1.pdf", file_id=doc_a.file_id, start=0.0, end=0.0, page=i + 1, source_type="pdf", locator=None, text=f"Doc A chunk {i}")
        for i in range(6)
    ]
    chunks_b = [
        SimpleNamespace(id=10 + i, title="lecture2.pdf", number="lecture2.pdf", file_id=doc_b.file_id, start=30.0, end=45.0, page=None, source_type="video", locator=None, text=f"Doc B chunk {i}")
        for i in range(6)
    ]
    chunks_by_doc = [("lecture1.pdf", chunks_a), ("lecture2.pdf", chunks_b)]
    sampled = select_multi_doc_chunks(chunks_by_doc, max_total_chunks=8)
    assert len(sampled) == 8
    assert sum(1 for c in sampled if c.file_id == doc_a.file_id) == 4
    assert sum(1 for c in sampled if c.file_id == doc_b.file_id) == 4

    with pytest.raises(ValueError, match="between 2 and 5"):
        generate_multi_doc_study_kit("Single Doc", [doc_a], [("lecture1.pdf", chunks_a)], Settings())

    seen_temps = []

    def fake_gen(_prompt, settings, **_kw):
        seen_temps.append(settings.llm_temperature)
        return {
            "summary": {
                "overview": "Cross-document overview integrating both lectures.",
                "key_takeaways": ["Combined takeaway [1]"],
                "definitions": [{"term": "Two-Phase Locking", "definition": "Serializability protocol.", "ref": 2}],
                "highlights": ["Core rule"],
            },
            "mcqs": [
                {"question": "Q1 from Doc A?", "options": ["A", "B", "C", "D"], "correct_index": 0, "explanation": "Exp A", "ref": 1},
                {"question": "Q2 from Doc B?", "options": ["A", "B", "C", "D"], "correct_index": 1, "explanation": "Exp B", "ref": 2},
            ],
            "flashcards": [{"front": "Term", "back": "Def", "tag": "Synthesis", "ref": 2}],
            "viva_questions": [{"question": "Compare A & B", "model_answer": "Both agree.", "difficulty": "Medium", "category": "Concept", "ref": 1}],
            "suggested_questions": ["How do these connect?"],
        }

    kit = generate_multi_doc_study_kit(
        "Distributed Systems Deck",
        [doc_a, doc_b],
        chunks_by_doc,
        Settings(llm_temperature=0.8),
        generate_json_fn=fake_gen,
    )
    assert seen_temps == [0.15]
    # Interleaved chunks: ref 1 -> Doc A, ref 2 -> Doc B
    assert kit["mcqs"][0]["citation"]["file_id"] == doc_a.file_id
    assert kit["mcqs"][0]["citation"]["title"] == "lecture1.pdf"
    assert kit["mcqs"][1]["citation"]["file_id"] == doc_b.file_id
    assert kit["mcqs"][1]["citation"]["title"] == "lecture2.pdf"
    assert kit["viva_questions"][0]["citation"]["file_id"] == doc_a.file_id


def test_export_markdown_and_anki_csv_formatting_and_escaping():
    kit = {
        "summary": {
            "overview": "Core overview.",
            "key_takeaways": ["Always hash passwords [1]"],
            "highlights": ["B+Trees support sequential scans"],
            "definitions": [{"term": "B-Tree, Balanced", "definition": "Multi-way \"search\" tree", "citation": {"ref": 1, "title": "db.pdf", "locator_label": "p. 4"}}],
        },
        "mcqs": [
            {"question": "Which index fits range queries?", "options": ["B+Tree", "Hash", "Bloom", "Bitmap"], "correct_index": 0, "explanation": "Leaves are linked.", "difficulty": "Medium", "citation": {"ref": 1, "title": "db.pdf", "locator_label": "p. 5"}},
        ],
        "flashcards": [
            {"front": "Define \"ACID\", briefly", "back": "Atomicity, Consistency\nIsolation, Durability", "tag": "Transactions", "citation": {"ref": 2, "title": "db.pdf", "locator_label": "p. 8"}},
        ],
        "viva_questions": [
            {"difficulty": "Hard", "category": "Concept", "question": "Explain MVCC", "model_answer": "Readers never block writers.", "citation": {"ref": 3, "title": "db.pdf", "locator_label": "p. 9"}},
        ],
    }
    md = export_study_kit_markdown("Systems Review", kit)
    assert "# Systems Review — Study & Interview Prep Guide" in md
    assert "## Concept Summary" in md
    assert "## Key Takeaways" in md
    assert "### Answer Key & Explanations" in md
    assert "## Viva & Interview Questions" in md

    import csv
    import io

    raw_csv = export_study_kit_anki_csv("Systems Review", kit)
    rows = list(csv.reader(io.StringIO(raw_csv)))
    assert rows[0] == ["Front", "Back", "Tags"]
    assert len(rows) == 2
    assert rows[1][0] == 'Define "ACID", briefly'
    assert "Atomicity, Consistency\nIsolation, Durability" in rows[1][1]
    assert "[2] (db.pdf · p. 8)" in rows[1][1]
    assert rows[1][2] == "systems_review transactions"


def test_study_deck_crud_and_export_endpoints(monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    import uuid
    from app.api import main as api_main
    from app.ingestion.models import FileStatus

    owner_id = uuid.uuid4()
    user = SimpleNamespace(id=owner_id, is_admin=False)
    doc1 = SimpleNamespace(file_id="a" * 32, owner_id=owner_id, name="algo.pdf", status=FileStatus.INDEXED.value, source_type="pdf", size_bytes=100, chunk_count=4, extra_metadata={"study_kit": {"mcqs": [{"id": "m1"}]}})
    doc2 = SimpleNamespace(file_id="b" * 32, owner_id=owner_id, name="os.pdf", status=FileStatus.INDEXED.value, source_type="pdf", size_bytes=200, chunk_count=3, extra_metadata={})
    docs_by_id = {doc1.file_id: doc1, doc2.file_id: doc2}
    stored_decks = {}
    audits = []

    class FakeSession:
        def get(self, _model, key):
            return docs_by_id.get(key) or stored_decks.get(key)

        def scalars(self, _stmt):
            return [*stored_decks.values()] if stored_decks else [
                SimpleNamespace(id=1, file_id=doc1.file_id, title=doc1.name, text="Graph search", start=0.0, page=1, source_type="pdf"),
            ]

        def add(self, obj):
            stored_decks[obj.file_id] = obj

        def commit(self):
            pass

        def delete(self, obj):
            stored_decks.pop(obj.file_id, None)

    session = FakeSession()
    monkeypatch.setattr(api_main, "record_audit", lambda _s, **kw: audits.append(kw))
    monkeypatch.setattr(api_main, "generate_multi_doc_study_kit", lambda title, docs, *_a, **_kw: {
        "summary": {"overview": f"Unified {title}", "key_takeaways": [], "definitions": [], "highlights": []},
        "mcqs": [{"id": "m1", "question": "Q", "options": ["A", "B", "C", "D"], "correct_index": 0, "explanation": "E", "difficulty": "Easy"}],
        "flashcards": [{"id": "f1", "front": "F", "back": "B", "tag": "Concept", "citation": {"ref": 1, "title": "algo.pdf", "locator_label": "p. 1"}}],
        "viva_questions": [{"id": "v1", "question": "V", "model_answer": "M", "difficulty": "Easy", "category": "Concept"}],
        "suggested_questions": [],
    })

    # Rejects fewer than 2 documents
    with pytest.raises(fastapi.HTTPException) as few_err:
        api_main.create_study_deck(
            api_main.StudyDeckCreateRequest(title="One", file_ids=[doc1.file_id], mode="ollama"),
            user,
            session,
            Settings(),
        )
    assert few_err.value.status_code == 422

    # Missing Gemini API key returns 400
    with pytest.raises(fastapi.HTTPException) as key_err:
        api_main.create_study_deck(
            api_main.StudyDeckCreateRequest(title="Midterm", file_ids=[doc1.file_id, doc2.file_id], mode="gemini"),
            user,
            session,
            Settings(gemini_api_key=None),
        )
    assert key_err.value.status_code == 400

    created = api_main.create_study_deck(
        api_main.StudyDeckCreateRequest(title="Midterm Prep", file_ids=[doc1.file_id, doc2.file_id], mode="ollama"),
        user,
        session,
        Settings(),
    )
    deck_id = created["id"]
    assert deck_id.startswith("deck-")
    assert len(created["source_documents"]) == 2
    assert created["study_stats"] == {"mcqs": 1, "flashcards": 1, "viva": 1}

    listed = api_main.list_study_decks(user, session)
    assert len(listed) == 1 and listed[0]["id"] == deck_id

    monkeypatch.setattr(api_main, "_owned_document", lambda _s, fid, _u, **_kw: stored_decks[fid])
    fetched = api_main.get_study_deck(deck_id, user, session)
    assert fetched["title"] == "Midterm Prep"

    md_resp = api_main.export_study_kit(deck_id, user, session, format="md")
    assert "Midterm Prep" in md_resp.body.decode("utf-8")
    assert 'filename="Midterm_Prep.md"' in md_resp.headers["Content-Disposition"]

    csv_resp = api_main.export_study_kit(deck_id, user, session, format="csv")
    assert 'F,"B\n\nSource: [1] (algo.pdf' in csv_resp.body.decode("utf-8-sig")
    assert 'filename="Midterm_Prep.csv"' in csv_resp.headers["Content-Disposition"]
    assert audits[-1]["action"] == "study_kit.exported"

    deleted = api_main.delete_study_deck(deck_id, user, session)
    assert deleted == {"deleted": deck_id}
    assert doc1.file_id in docs_by_id and doc2.file_id in docs_by_id  # underlying documents untouched
