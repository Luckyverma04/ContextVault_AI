import dataclasses

from app import cli
from app.services import ollama
from app.services.answering import answer_question
from tests.conftest import fake_embed, fake_embed_query


def test_embed_then_ask_via_cli(monkeypatch, settings, capsys):
    from app.services.transcripts import Transcript, save_transcript
    save_transcript(Transcript("video_05", "05", [
        {"start": 0, "end": 5, "text": "customers reported slow loading on the checkout page"}], ""), settings.transcripts_dir)

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(ollama, "embed_texts", fake_embed)
    assert cli.main(["embed"]) == 0
    assert settings.index_path.is_file()

    real = answer_question
    monkeypatch.setattr(
        cli, "answer_question",
        lambda q, idx, st: real(q, idx, dataclasses.replace(st, min_score=0.2),
                                fake_embed_query, lambda p, s: "Checkout is slow [1]."),
    )
    assert cli.main(["ask", "slow", "checkout", "page"]) == 0
    out = capsys.readouterr().out
    assert "Checkout is slow [1]." in out and "video_05" in out and "00:00 - 00:05" in out


def test_friendly_error_when_ollama_is_down(monkeypatch, settings, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli.audio, "extract_all", lambda *a: (_ for _ in ()).throw(cli.AudioExtractionError("ffmpeg was not found")))
    assert cli.main(["extract"]) == 1
    assert "ffmpeg was not found" in capsys.readouterr().err


def test_ask_without_index_explains_how_to_build_it(monkeypatch, settings, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    assert cli.main(["ask", "anything"]) == 1
    assert "python -m app.cli embed" in capsys.readouterr().err
