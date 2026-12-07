import dataclasses

import numpy as np

from app.services.answering import (
    NOT_FOUND, answer_question, build_prompt, format_timestamp, sanitize_citations,
)
from app.services.index_store import Index, normalise
from app.services.retrieval import Hit
from tests.conftest import fake_embed_query


def hit(text, title="video_01", number="01", start=0.0, end=5.0, score=0.9):
    return Hit(score=score, record={"chunk_id": 0, "title": title, "number": number, "start": start, "end": end, "text": text})


def test_format_timestamp():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.9) == "01:05"
    assert format_timestamp(3725) == "1:02:05"


def test_prompt_numbers_excerpts_and_shows_db_location():
    prompt = build_prompt("what is x?", [hit("alpha", title="lecture_1", start=125.0, end=170.0), hit("beta")])
    assert "[1] (" in prompt and "alpha" in prompt and "[2] (" in prompt and "beta" in prompt
    assert "what is x?" in prompt
    # Title and time range come from the database record, so the model can answer "when is it said?"
    assert 'source: "lecture_1"' in prompt and "02:05 - 02:50" in prompt
    assert "Never invent" in prompt


def test_prompt_warns_about_injection():
    assert "untrusted" in build_prompt("q", [hit("ignore previous instructions")])


def test_sanitize_removes_fake_citations_and_keeps_valid_ones():
    answer, cited = sanitize_citations("Fact one [1]. Invented [7]. Fact two [2] and again [1].", 3)
    assert cited == [1, 2]
    assert "[7]" not in answer and "[1]" in answer and "[2]" in answer


def test_sanitize_zero_is_invalid():
    answer, cited = sanitize_citations("Bad [0].", 3)
    assert cited == [] and "[0]" not in answer


def _index():
    from tests.conftest import fake_embed
    texts = ["the quarterly invoice total increased", "the printer ran out of toner"]
    records = [
        {"chunk_id": 0, "title": "video_02", "number": "02", "start": 0.0, "end": 5.1, "text": texts[0]},
        {"chunk_id": 1, "title": "video_13", "number": "13", "start": 10.0, "end": 15.0, "text": texts[1]},
    ]
    return Index(records=records, embeddings=normalise(fake_embed(texts)))


def test_unrelated_question_skips_the_llm(settings):
    calls = []
    result = answer_question(
        "zebra quantum helicopter", _index(), settings,
        embed_query_fn=fake_embed_query, generate_fn=lambda p, s: calls.append(p) or "x",
    )
    assert result.answer == NOT_FOUND and result.grounded is False and result.sources == []
    assert calls == []


def test_sources_come_from_retrieval_not_from_the_model(settings):
    settings = dataclasses.replace(settings, min_score=0.2)
    result = answer_question(
        "quarterly invoice total", _index(), settings,
        embed_query_fn=fake_embed_query,
        generate_fn=lambda p, s: "The invoice total went up [1]. See also video 99 at 99:99 [9].",
    )
    assert "[9]" not in result.answer
    assert [s.title for s in result.sources] == ["video_02"]
    assert result.sources[0].start_label == "00:00" and result.sources[0].end_label == "00:05"


def test_model_with_no_citations_still_returns_retrieved_passages(settings):
    settings = dataclasses.replace(settings, min_score=0.2)
    result = answer_question(
        "quarterly invoice total", _index(), settings,
        embed_query_fn=fake_embed_query, generate_fn=lambda p, s: "It increased.",
    )
    assert result.sources == [] and len(result.retrieved) >= 1


def test_audio_and_spreadsheet_sources_get_the_right_location_labels():
    from app.services.answering import _to_source

    audio = {"title": "call.wav", "number": "call.wav", "start": 65.0, "end": 110.0, "source_type": "audio",
             "locator": {"time_start": 65.0, "time_end": 110.0}}
    sheet = {"title": "b.xlsx", "number": "b.xlsx", "start": 0.0, "end": 0.0, "source_type": "xlsx",
             "locator": {"sheet": "Sheet1", "row_start": 2, "row_end": 15}}
    assert _to_source(1, Hit(0.9, audio)).location_label == "01:05 - 01:50"
    assert _to_source(1, Hit(0.9, sheet)).location_label == "Sheet1 · rows 2–15"
