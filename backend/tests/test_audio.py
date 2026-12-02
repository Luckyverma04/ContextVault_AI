import subprocess
from types import SimpleNamespace

import pytest

from app.services import audio
from app.services.audio import AudioExtractionError


def test_command_is_safe_and_whisper_friendly(monkeypatch, tmp_path):
    captured = {}

    def fake_run(cmd, capture_output):
        captured["cmd"] = cmd
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    audio.extract_audio(tmp_path / "v.mp4", tmp_path / "out" / "v.mp3")
    cmd = captured["cmd"]
    assert cmd[0] == "ffmpeg" and "-y" in cmd and "-vn" in cmd
    assert cmd[cmd.index("-ar") + 1] == "16000" and cmd[cmd.index("-ac") + 1] == "1"
    assert (tmp_path / "out").is_dir()  # output folder is created for you


def test_ffmpeg_not_installed(monkeypatch, tmp_path):
    def missing(*a, **k):
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(AudioExtractionError, match="Install FFmpeg"):
        audio.extract_audio(tmp_path / "v.mp4", tmp_path / "v.mp3")


def test_ffmpeg_failure_includes_reason(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr=b"bad codec"))
    with pytest.raises(AudioExtractionError, match="bad codec"):
        audio.extract_audio(tmp_path / "v.mp4", tmp_path / "v.mp3")


def test_extract_all_skips_non_video_and_reports_failures(monkeypatch, tmp_path):
    videos, audios = tmp_path / "videos", tmp_path / "audios"
    videos.mkdir()
    for name in ("a.mp4", "b.MKV", "notes.txt", "c.mov"):
        (videos / name).write_text("x")

    def fake_run(cmd, capture_output):
        ok = "c.mov" not in cmd[3]
        return SimpleNamespace(returncode=0 if ok else 1, stderr=b"" if ok else b"corrupt")

    monkeypatch.setattr(subprocess, "run", fake_run)
    done, failed = audio.extract_all(videos, audios)
    assert sorted(p.name for p in done) == ["a.mp3", "b.mp3"]
    assert [v.name for v, _ in failed] == ["c.mov"]


def test_missing_videos_folder(tmp_path):
    with pytest.raises(AudioExtractionError, match="not found"):
        audio.extract_all(tmp_path / "nope", tmp_path / "audios")
