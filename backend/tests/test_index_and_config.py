import numpy as np
import pytest

from app.core.config import get_settings
from app.services.index_store import build_index, load_index, normalise, save_index
from app.services.transcripts import Transcript, load_transcripts, save_transcript, title_and_number
from tests.conftest import fake_embed


def transcript(title="video_01", number="01"):
    return Transcript(title=title, number=number, segments=[
        {"start": 0.0, "end": 5.0, "text": "hello there"}, {"start": 5.0, "end": 9.0, "text": "general kenobi"},
    ], text="hello there general kenobi")


def test_title_and_number(tmp_path):
    assert title_and_number(tmp_path / "video_07.mp3") == ("video_07", "07")
    assert title_and_number(tmp_path / "intro.mp3") == ("intro", "intro")


def test_transcript_roundtrip_keeps_legacy_format(tmp_path):
    path = save_transcript(transcript(), tmp_path)
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"chunks", "text"}
    assert set(data["chunks"][0]) == {"number", "title", "start", "end", "text"}
    loaded = load_transcripts(tmp_path)
    assert loaded[0].title == "video_01" and len(loaded[0].segments) == 2


def test_load_transcripts_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_transcripts(tmp_path / "nope")


def test_non_ascii_text_survives(tmp_path):
    t = Transcript("v_1", "1", [{"start": 0, "end": 1, "text": "नमस्ते दुनिया"}], "नमस्ते")
    save_transcript(t, tmp_path)
    assert load_transcripts(tmp_path)[0].segments[0]["text"] == "नमस्ते दुनिया"


def test_build_save_load_roundtrip(settings):
    index = build_index([transcript(), transcript("video_02", "02")], settings, fake_embed)
    assert len(index) == 2 and index.records[1]["chunk_id"] == 1
    assert np.allclose(np.linalg.norm(index.embeddings, axis=1), 1.0, atol=1e-5)
    save_index(index, settings.index_path)
    again = load_index(settings.index_path)
    assert again.records == index.records and np.allclose(again.embeddings, index.embeddings)


def test_build_index_without_text_fails(settings):
    with pytest.raises(ValueError):
        build_index([Transcript("v", "1", [], "")], settings, fake_embed)


def test_load_missing_index_tells_you_what_to_run(settings):
    with pytest.raises(FileNotFoundError, match="python -m app.cli embed"):
        load_index(settings.index_path)


def test_normalise_handles_zero_vectors():
    assert np.allclose(normalise(np.zeros((1, 3))), 0)


def test_config_env_overrides(monkeypatch):
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("MIN_SCORE", "0.5")
    monkeypatch.setenv("OLLAMA_URL", "http://example:1234/")
    monkeypatch.setenv("WHISPER_LANGUAGE", "hi")
    s = get_settings()
    assert (s.top_k, s.min_score, s.ollama_url, s.whisper_language) == (3, 0.5, "http://example:1234", "hi")


def test_blank_whisper_language_means_auto_detect(monkeypatch):
    monkeypatch.setenv("WHISPER_LANGUAGE", "")
    assert get_settings().whisper_language is None
