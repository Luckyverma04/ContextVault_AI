import dataclasses
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import cli
from app.ingestion.extractors import ExtractionContext, media_extractor
from app.ingestion.manifest import Manifest
from app.ingestion.models import ErrorCode, FileStatus, IngestionError
from app.ingestion.pipeline import ingest_paths
from app.ingestion.safety import sha256_file
from app.services import audio, ollama, transcription
from app.services.answering import answer_question
from app.services.audio import AudioExtractionError
from app.services.index_store import load_index
from app.services.transcripts import Transcript
from tests.conftest import fake_embed, fake_embed_query
from tests.ingest_helpers import write_fake_mp3, write_fake_mp4, write_wav

SEGMENTS = [
    {"start": 0.0, "end": 20.0, "text": "welcome to the quarterly pricing review"},
    {"start": 20.0, "end": 40.0, "text": "the enterprise plan costs more than the starter plan"},
    {"start": 40.0, "end": 60.0, "text": "refunds are processed within five business days"},
    {"start": 60.0, "end": 80.0, "text": "thanks everyone see you next quarter"},
]
HAS_FFMPEG = shutil.which("ffmpeg") is not None


@pytest.fixture
def media(monkeypatch):
    """Replace FFmpeg and Whisper with recorders; everything else (cache, chunking, index) is real."""
    state = SimpleNamespace(extract_calls=[], transcribe_calls=[], segments=list(SEGMENTS),
                            extract_error=None, transcribe_error=None, work_dirs=[])

    def fake_extract_audio(src, dst, ffmpeg_bin="ffmpeg"):
        state.extract_calls.append((Path(src), Path(dst)))
        state.work_dirs.append(Path(dst).parent)
        if state.extract_error:
            raise state.extract_error
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"mp3")
        return dst

    def fake_transcribe(audio_path, settings):
        state.transcribe_calls.append(Path(audio_path))
        assert Path(audio_path).is_file()  # the intermediate audio exists while Whisper runs
        if state.transcribe_error:
            raise state.transcribe_error
        return Transcript(title=Path(audio_path).stem, number="0", segments=list(state.segments), text="full text")

    monkeypatch.setattr(audio, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(transcription, "transcribe_audio", fake_transcribe)
    return state


def run(settings, *paths, embed=fake_embed):
    return ingest_paths([*paths], settings, embed)


def ask(settings, question, answer="ok [1]."):
    s = dataclasses.replace(settings, min_score=0.2)
    return answer_question(question, load_index(s.index_path), s, fake_embed_query, lambda p, st: answer)


def cache_files(settings):
    d = settings.transcript_cache_dir
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


# ---- end to end -----------------------------------------------------------------------------------------
def test_wav_is_transcribed_chunked_and_cited_with_timestamps(tmp_path, settings, media):
    wav = write_wav(tmp_path / "standup.wav")
    report = run(settings, wav)
    assert report.outcomes[0].status == FileStatus.INDEXED and report.outcomes[0].chunks == 2

    records = load_index(settings.index_path).records
    assert [(r["start"], r["end"]) for r in records] == [(0.0, 60.0), (60.0, 80.0)]  # merge_segments windows
    assert {r["source_type"] for r in records} == {"audio"} and {r["title"] for r in records} == {"standup.wav"}
    node, = list(Manifest.load(settings.manifest_file))
    assert node.source_type == "wav" and node.status == FileStatus.INDEXED and node.chunk_count == 2

    r = ask(settings, "refunds processed business days")
    assert (r.sources[0].title, r.sources[0].location_label) == ("standup.wav", "00:00 - 01:00")
    r = ask(settings, "thanks everyone next quarter")
    assert r.sources[0].location_label == "01:00 - 01:20" and r.sources[0].source_type == "audio"


def test_mp3_is_supported(tmp_path, settings, media):
    assert run(settings, write_fake_mp3(tmp_path / "call.mp3")).outcomes[0].status == FileStatus.INDEXED
    assert load_index(settings.index_path).records[0]["source_type"] == "audio"
    assert list(Manifest.load(settings.manifest_file))[0].source_type == "mp3"


@pytest.mark.parametrize("name, header", [
    ("clip.mp4", b"\x00\x00\x00\x18ftypisom"),
    ("clip.mov", b"\x00\x00\x00\x14ftypqt  "),
    ("clip.mkv", b"\x1a\x45\xdf\xa3\x93\x42\x82\x88matroska"),
    ("clip.webm", b"\x1a\x45\xdf\xa3\x93\x42\x82\x88webm"),
])
def test_video_formats_use_the_same_pipeline_and_are_cited_like_legacy_video(tmp_path, settings, media, name, header):
    f = tmp_path / name
    f.write_bytes(header + b"\x01" * 200)
    assert run(settings, f).outcomes[0].status == FileStatus.INDEXED
    rec = load_index(settings.index_path).records[0]
    assert rec["source_type"] == "video" and (rec["start"], rec["end"]) == (0.0, 60.0)
    assert ask(settings, "enterprise plan costs starter").sources[0].location_label == "00:00 - 01:00"


def test_chunking_follows_the_configured_window_and_overlap(tmp_path, settings, media):
    s = dataclasses.replace(settings, chunk_target_seconds=30.0, chunk_overlap_seconds=0.0)
    run(s, write_fake_mp3(tmp_path / "a.mp3"))
    assert [(r["start"], r["end"]) for r in load_index(s.index_path).records] == [(0.0, 40.0), (40.0, 80.0)]


def test_ffmpeg_gets_an_absolute_path_and_the_extracted_audio_is_removed(tmp_path, settings, media, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = write_fake_mp3(tmp_path / "-weird name.mp3")
    run(settings, Path("-weird name.mp3"))
    (src, dst), = media.extract_calls
    assert src.is_absolute() and not src.name == "" and str(src).startswith(str(tmp_path.resolve()))
    assert dst.name == f"{sha256_file(f)}.mp3" and dst.suffix == ".mp3"
    assert not dst.parent.exists()  # private temp folder deleted afterwards


def test_temp_audio_is_removed_even_when_transcription_fails(tmp_path, settings, media):
    media.transcribe_error = RuntimeError("model exploded")
    o = run(settings, write_fake_mp3(tmp_path / "a.mp3")).outcomes[0]
    assert o.status == FileStatus.FAILED and o.error_code == ErrorCode.EXTRACTION_FAILED and "model exploded" in o.message
    assert not media.work_dirs[0].exists()


# ---- SHA-256 transcript cache ---------------------------------------------------------------------------------
def test_transcript_is_cached_under_the_files_sha256(tmp_path, settings, media):
    f = write_fake_mp3(tmp_path / "a.mp3")
    run(settings, f)
    sha = sha256_file(f)
    assert cache_files(settings) == [f"{sha}.json"]
    data = json.loads((settings.transcript_cache_dir / f"{sha}.json").read_text(encoding="utf-8"))
    assert data["sha256"] == sha and data["segments"][0] == SEGMENTS[0] and data["text"] == "full text"
    assert data["params"] == {"model": settings.whisper_model, "language": None, "task": "transcribe"}


def test_cache_default_is_next_to_the_index_not_in_the_legacy_folders(tmp_path, settings, media):
    assert settings.transcript_cache_dir == settings.index_path.parent / "cache" / "transcripts"
    run(settings, write_fake_mp3(tmp_path / "a.mp3"))
    assert not settings.audios_dir.exists() and not settings.transcripts_dir.exists()  # `embed` never sees it


def test_transcription_survives_a_failed_embedding_and_is_not_repeated(tmp_path, settings, media):
    f = write_fake_mp3(tmp_path / "a.mp3")

    def broken(texts, st):
        raise ollama.OllamaError("Cannot reach Ollama")

    first = run(settings, f, embed=broken).outcomes[0]
    assert first.status == FileStatus.FAILED and first.error_code == ErrorCode.EMBEDDING_FAILED
    assert len(media.transcribe_calls) == 1 and len(cache_files(settings)) == 1

    second = run(settings, f).outcomes[0]
    assert second.status == FileStatus.INDEXED
    assert len(media.transcribe_calls) == 1 and len(media.extract_calls) == 1  # no second ffmpeg/whisper run


def test_same_audio_under_a_new_name_after_losing_the_index_reuses_the_cache(tmp_path, settings, media):
    a = write_fake_mp3(tmp_path / "original.mp3")
    run(settings, a)
    settings.index_path.unlink()
    settings.manifest_file.unlink()
    b = tmp_path / "renamed copy.mp3"
    b.write_bytes(a.read_bytes())
    assert run(settings, b).outcomes[0].status == FileStatus.INDEXED
    assert len(media.transcribe_calls) == 1 and load_index(settings.index_path).records[0]["title"] == "renamed copy.mp3"


def test_identical_upload_is_a_duplicate_before_any_transcription(tmp_path, settings, media):
    a = write_fake_mp3(tmp_path / "a.mp3")
    b = tmp_path / "b.mp3"
    b.write_bytes(a.read_bytes())
    report = run(settings, a, b)
    assert [o.status for o in report.outcomes] == [FileStatus.INDEXED, FileStatus.DUPLICATE]
    assert len(media.transcribe_calls) == 1


def test_cache_is_not_used_when_whisper_settings_change(tmp_path, settings, media):
    f = write_fake_mp3(tmp_path / "a.mp3")
    run(settings, f, embed=lambda t, s: (_ for _ in ()).throw(RuntimeError("x")))
    run(dataclasses.replace(settings, whisper_task="translate"), f, embed=lambda t, s: (_ for _ in ()).throw(RuntimeError("x")))
    assert len(media.transcribe_calls) == 2  # a translation must not be served from a transcription cache
    run(dataclasses.replace(settings, whisper_task="translate"), f)
    assert len(media.transcribe_calls) == 2  # but the matching one is reused


@pytest.mark.parametrize("garbage", ["{not json", "[]", '{"version": 99}', '{"version":1,"segments":[{"start":"x"}]}'])
def test_corrupt_or_stale_cache_is_ignored_and_rewritten(tmp_path, settings, media, garbage):
    f = write_fake_mp3(tmp_path / "a.mp3")
    cache = settings.transcript_cache_dir
    cache.mkdir(parents=True)
    (cache / f"{sha256_file(f)}.json").write_text(garbage, encoding="utf-8")
    assert run(settings, f).outcomes[0].status == FileStatus.INDEXED
    assert len(media.transcribe_calls) == 1
    assert json.loads((cache / f"{sha256_file(f)}.json").read_text(encoding="utf-8"))["version"] == 1


def test_a_cache_entry_for_other_content_is_not_trusted(tmp_path, settings, media):
    f = write_fake_mp3(tmp_path / "a.mp3")
    other = write_fake_mp3(tmp_path / "b.mp3", salt="different")
    run(settings, other)
    cache = settings.transcript_cache_dir
    shutil.copy(cache / f"{sha256_file(other)}.json", cache / f"{sha256_file(f)}.json")  # wrong content under f's name
    run(settings, f)
    assert len(media.transcribe_calls) == 2


def test_unwritable_cache_does_not_fail_the_ingest(tmp_path, settings, media):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    s = dataclasses.replace(settings, transcript_cache_path=blocker / "sub")
    assert run(s, write_fake_mp3(tmp_path / "a.mp3")).outcomes[0].status == FileStatus.INDEXED


def test_cache_file_name_can_only_be_a_hash(settings):
    with pytest.raises(ValueError):
        media_extractor.cache_file(settings, "../../etc/passwd")
    assert media_extractor.cache_file(settings, "a" * 64).name == "a" * 64 + ".json"


def test_cache_dir_can_be_set_by_environment(tmp_path, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("TRANSCRIPT_CACHE_DIR", str(tmp_path / "tc"))
    assert get_settings().transcript_cache_dir == tmp_path / "tc"


def test_silence_is_reported_and_remembered(tmp_path, settings, media):
    media.segments = []
    f = write_fake_mp3(tmp_path / "quiet.mp3")
    o = run(settings, f).outcomes[0]
    assert o.status == FileStatus.FAILED and o.error_code == ErrorCode.EMPTY_CONTENT and "No speech" in o.message
    assert not settings.index_path.exists()
    run(settings, f)
    assert len(media.transcribe_calls) == 1  # "no speech" is cached too


# ---- filename collisions -----------------------------------------------------------------------------------------
def test_different_files_with_the_same_name_do_not_collide(tmp_path, settings, media):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    a = write_fake_mp3(tmp_path / "x" / "meeting.mp3", salt="A")
    b = write_fake_mp3(tmp_path / "y" / "meeting.mp3", salt="B")
    media.segments = [{"start": 0.0, "end": 5.0, "text": "alpha apples"}]
    ra = run(settings, a).outcomes[0]
    media.segments = [{"start": 0.0, "end": 5.0, "text": "beta bananas"}]
    rb = run(settings, b).outcomes[0]

    assert (ra.status, rb.status) == (FileStatus.INDEXED, FileStatus.INDEXED) and ra.file_id != rb.file_id
    assert len(cache_files(settings)) == 2
    assert media.extract_calls[0][1] != media.extract_calls[1][1]  # distinct intermediate audio names
    texts = {r["file_id"]: r["text"] for r in load_index(settings.index_path).records}
    assert texts[ra.file_id] == "alpha apples" and texts[rb.file_id] == "beta bananas"  # nothing overwritten
    assert [n.name for n in Manifest.load(settings.manifest_file)] == ["meeting.mp3", "meeting.mp3"]


def test_same_stem_with_different_extensions_do_not_collide(tmp_path, settings, media):
    run(settings, write_wav(tmp_path / "talk.wav"), write_fake_mp3(tmp_path / "talk.mp3"), write_fake_mp4(tmp_path / "talk.mp4"))
    assert len(cache_files(settings)) == 3 and len(load_index(settings.index_path).records) == 6


def test_a_batch_with_the_same_recording_twice_in_different_formats_still_works(tmp_path, settings, media):
    run(settings, write_fake_mp4(tmp_path / "v.mp4"), write_fake_mp4(tmp_path / "v2.mp4", salt="x"))
    assert len(media.extract_calls) == 2 and len({d for _, d in media.extract_calls}) == 2


# ---- failures map to clear, stable error codes ---------------------------------------------------------------------
@pytest.mark.parametrize("message, code", [
    ("ffmpeg was not found. Install FFmpeg and make sure it is on your PATH.", ErrorCode.DEPENDENCY_MISSING),
    ("ffmpeg failed for a.mp4: Output file does not contain any stream", ErrorCode.EMPTY_CONTENT),
    ("ffmpeg failed for a.mp4: Invalid data found when processing input", ErrorCode.CORRUPT_FILE),
])
def test_ffmpeg_failures(tmp_path, settings, media, message, code):
    media.extract_error = AudioExtractionError(message)
    o = run(settings, write_fake_mp4(tmp_path / "a.mp4")).outcomes[0]
    assert o.status == FileStatus.FAILED and o.error_code == code
    assert not settings.index_path.exists() and cache_files(settings) == []  # a failed read is never cached


def test_whisper_not_installed(tmp_path, settings, media):
    media.transcribe_error = RuntimeError("Whisper is not installed. Run: pip install -r requirements-whisper.txt")
    o = run(settings, write_fake_mp3(tmp_path / "a.mp3")).outcomes[0]
    assert o.error_code == ErrorCode.DEPENDENCY_MISSING and "requirements-whisper" in o.message


def test_one_bad_media_file_does_not_stop_the_batch(tmp_path, settings, media):
    good = write_fake_mp3(tmp_path / "good.mp3")
    txt = tmp_path / "n.txt"
    txt.write_text("plain notes about pricing", encoding="utf-8")
    media.extract_error = AudioExtractionError("ffmpeg failed for x: Invalid data")
    bad = write_fake_mp4(tmp_path / "bad.mp4")
    report = run(settings, bad, txt)
    media.extract_error = None
    report2 = run(settings, good)
    assert [o.status for o in report.outcomes] == [FileStatus.FAILED, FileStatus.INDEXED]
    assert report2.outcomes[0].status == FileStatus.INDEXED


def test_extractor_can_be_called_directly(tmp_path, settings, media):
    f = write_fake_mp3(tmp_path / "a.mp3")
    ctx = ExtractionContext(settings=settings, sha256=sha256_file(f))
    first = media_extractor.extract(f, SimpleNamespace(), ctx)
    second = media_extractor.extract(f, SimpleNamespace(), ctx)
    assert first.metadata["cached"] is False and second.metadata["cached"] is True
    assert first.metadata["duration_seconds"] == 80.0 and [c[0] for c in first.chunks] == [c[0] for c in second.chunks]
    with pytest.raises(IngestionError):
        media.segments = []
        media_extractor.extract(f, SimpleNamespace(), ExtractionContext(settings=settings, sha256="b" * 64))


# ---- the CLI ----------------------------------------------------------------------------------------------------------
def test_cli_ingest_audio_then_ask_shows_a_timestamp_citation(monkeypatch, tmp_path, settings, media, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(ollama, "embed_texts", fake_embed)
    real = answer_question
    monkeypatch.setattr(cli, "answer_question", lambda q, i, st: real(
        q, i, dataclasses.replace(st, min_score=0.2), fake_embed_query, lambda p, s: "Refunds take five days [1]."))
    wav = write_wav(tmp_path / "support call.wav")
    assert cli.main(["ingest", str(wav)]) == 0
    assert "[indexed  ] support call.wav  2 chunk(s)" in capsys.readouterr().out
    assert cli.main(["ask", "refunds processed business days"]) == 0
    out = capsys.readouterr().out
    assert "support call.wav · 00:00 - 01:00" in out


def test_legacy_embed_keeps_uploaded_media_and_does_not_double_index_it(monkeypatch, tmp_path, settings, media):
    from app.services.transcripts import save_transcript

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(ollama, "embed_texts", fake_embed)
    save_transcript(Transcript("video_01", "01", [{"start": 0.0, "end": 5.0, "text": "legacy video words"}], ""), settings.transcripts_dir)
    run(settings, write_wav(tmp_path / "upload.wav"))
    assert cli.main(["embed"]) == 0
    records = load_index(settings.index_path).records
    assert sorted(r["title"] for r in records) == ["upload.wav", "upload.wav", "video_01"]  # 2 audio chunks + 1 legacy
    assert sum(1 for r in records if r.get("file_id")) == 2


# ---- real FFmpeg (skipped where it is not installed) -------------------------------------------------------------
class _FakeWhisper:
    calls: list = []

    def transcribe(self, path, **options):
        _FakeWhisper.calls.append(path)
        assert path.endswith(".mp3") and Path(path).stat().st_size > 0  # a real 16 kHz mp3 produced by ffmpeg
        return {"segments": [{"start": 0.0, "end": 2.0, "text": " real ffmpeg output"}], "text": "real ffmpeg output"}


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_real_ffmpeg_wav_and_video_end_to_end(tmp_path, settings, monkeypatch):
    monkeypatch.setattr(transcription, "_load_model", lambda name: _FakeWhisper())
    wav = write_wav(tmp_path / "tone.wav", seconds=1)
    mp4 = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=500:duration=1",
         "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=1", "-shortest", "-pix_fmt", "yuv420p", str(mp4)],
        check=True,
    )
    report = run(settings, wav, mp4)
    assert [o.status for o in report.outcomes] == [FileStatus.INDEXED, FileStatus.INDEXED]
    assert {r["source_type"] for r in load_index(settings.index_path).records} == {"audio", "video"}
    assert len(cache_files(settings)) == 2


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_real_ffmpeg_rejects_garbage_and_video_without_audio(tmp_path, settings, monkeypatch):
    monkeypatch.setattr(transcription, "_load_model", lambda name: _FakeWhisper())
    garbage = write_fake_mp4(tmp_path / "broken.mp4")
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1", "-pix_fmt", "yuv420p", str(silent)],
        check=True,
    )
    bad, no_audio = run(settings, garbage, silent).outcomes
    assert bad.error_code == ErrorCode.CORRUPT_FILE
    assert no_audio.error_code == ErrorCode.EMPTY_CONTENT and "no audio track" in no_audio.message
