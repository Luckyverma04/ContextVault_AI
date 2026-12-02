"""End-to-end over the real sample transcripts in /jsons, using the fake embedder
(no Ollama or Whisper needed)."""
import dataclasses

import pytest

from app.core.config import REPO_ROOT
from app.services.answering import NOT_FOUND, answer_question
from app.services.index_store import build_index, save_index, load_index
from app.services.transcripts import load_transcripts
from tests.conftest import fake_embed, fake_embed_query

SAMPLES = REPO_ROOT / "jsons"
pytestmark = pytest.mark.skipif(not SAMPLES.is_dir(), reason="sample transcripts not present")


@pytest.fixture
def sample_index(settings):
    settings = dataclasses.replace(settings, min_score=0.3)
    index = build_index(load_transcripts(SAMPLES), settings, fake_embed)
    save_index(index, settings.index_path)
    return load_index(settings.index_path), settings


def test_finds_the_right_video(sample_index):
    index, settings = sample_index
    result = answer_question(
        "quarterly invoice total increased", index, settings,
        embed_query_fn=fake_query, generate_fn=lambda p, s: "It went up 12% [1].",
    )
    assert result.sources and result.sources[0].title == "video_02"


def test_finds_a_second_topic(sample_index):
    index, settings = sample_index
    result = answer_question(
        "office printer toner", index, settings,
        embed_query_fn=fake_query, generate_fn=lambda p, s: "Toner ran out [1].",
    )
    assert result.sources[0].title == "video_13"


def test_out_of_scope_question_is_not_answered(sample_index):
    index, settings = sample_index
    result = answer_question(
        "explain kubernetes pod autoscaling", index, settings,
        embed_query_fn=fake_query, generate_fn=lambda p, s: pytest.fail("LLM must not be called"),
    )
    assert result.answer == NOT_FOUND


def fake_query(text, settings):
    return fake_embed_query(text, settings)
