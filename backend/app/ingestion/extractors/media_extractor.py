"""Audio (MP3, WAV) and video (MP4, MOV, MKV, WEBM) extractor.

Reuses the existing pipeline pieces instead of duplicating them:

    audio.extract_audio -> transcription.transcribe_audio -> chunking.merge_segments

(`ollama.embed_texts` is applied afterwards by the ingestion pipeline like for every other type.)
Chunks keep Whisper's timestamps, so citations read `00:45 - 01:30`.

Transcript cache
----------------
Transcribing is by far the slowest step, so the segments are cached as
`<transcript_cache_dir>/<sha256-of-the-uploaded-file>.json`. The same bytes are never transcribed
twice, e.g. when embedding failed after transcription, when the manifest was reset, or when the
same recording is uploaded under another name. A cache entry only counts if it was produced with
the same Whisper model / language / task; otherwise the file is transcribed again.

No filename collisions
----------------------
Nothing here is named after the uploaded file. The intermediate MP3 lives in a fresh private
temp folder as `<sha256>.mp3` and is deleted afterwards; the cache is keyed by content hash.
Two different files that are both called `meeting.mp4` therefore cannot overwrite each other's
audio or transcript, and uploaded media never lands in the legacy `audios/` / `jsons/` folders
(which `embed` indexes, so that would index the same recording twice).
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from app.core.config import Settings
from app.core.fsutil import replace_with_retry
from app.ingestion.extractors import ExtractionContext
from app.ingestion.models import ErrorCode, ExtractionResult, IngestionError, Locator
from app.ingestion.safety import SafetyLimits
from app.services import audio, transcription
from app.services.audio import AudioExtractionError
from app.services.chunking import merge_segments

log = logging.getLogger(__name__)

CACHE_VERSION = 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_NO_AUDIO_HINTS = ("does not contain any stream", "matches no streams", "no audio")
MEDIA_WINDOW_SECONDS = 60.0


# ---- transcript cache ----------------------------------------------------------------------
def _params(settings: Settings) -> dict:
    return {"model": settings.whisper_model, "language": settings.whisper_language, "task": settings.whisper_task}


def cache_file(settings: Settings, sha256: str) -> Path:
    if not _SHA256.match(sha256):  # the name comes from a hash; never let it be anything else
        raise ValueError("sha256 must be 64 lowercase hex characters")
    return settings.transcript_cache_dir / f"{sha256}.json"


def load_cached_segments(settings: Settings, sha256: str) -> Optional[list[dict]]:
    """Cached segments for this content and Whisper settings, or None (missing/stale/corrupt)."""
    path = cache_file(settings, sha256)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION or data.get("sha256") != sha256 or data.get("params") != _params(settings):
            return None
        segments = [
            {"start": float(s["start"]), "end": float(s["end"]), "text": str(s["text"])} for s in data["segments"]
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        log.warning("Ignoring unreadable transcript cache %s (%s)", path.name, exc)
        return None
    return segments


def store_cached_segments(settings: Settings, sha256: str, segments: list[dict], text: str) -> None:
    """Atomically write the cache entry. A failure here is logged, never fatal."""
    path = cache_file(settings, sha256)
    payload = {
        "version": CACHE_VERSION, "sha256": sha256, "params": _params(settings),
        "segments": segments, "text": text,
    }
    tmp_name = ""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        replace_with_retry(tmp_name, str(path))
    except OSError as exc:
        log.warning("Could not write transcript cache %s (%s)", path.name, exc)
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def media_windows(segments: list[dict], window_seconds: float = MEDIA_WINDOW_SECONDS) -> list[list[dict]]:
    """Group transcript segments into stable chronological time windows."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    windows: dict[int, list[dict]] = {}
    for segment in sorted(segments, key=lambda item: (float(item["start"]), float(item["end"]))):
        index = int(float(segment["start"]) // window_seconds)
        windows.setdefault(index, []).append(segment)
    return [windows[index] for index in sorted(windows)]


def _checkpoint_windows(segments: list[dict], checkpoint: dict | None) -> tuple[list[list[dict]], int]:
    windows = media_windows(segments)
    checkpoint = checkpoint or {}
    completed = int(checkpoint.get("last_completed_window_index", -1))
    prior = checkpoint.get("extracted_segments") or []
    merged: dict[tuple[float, float, str], dict] = {
        (float(item["start"]), float(item["end"]), str(item["text"])): item for item in prior
        if isinstance(item, dict) and {"start", "end", "text"} <= item.keys()
    }
    return windows, completed


def merge_media_checkpoint(segments: list[dict], checkpoint: dict | None = None,
                           save: callable | None = None) -> list[dict]:
    """Resume window processing and persist each completed window atomically.

    Whisper transcript extraction is local; the checkpoint is applied to the expensive
    downstream media-window assembly, so a retry never duplicates already completed windows.
    """
    windows, completed = _checkpoint_windows(segments, checkpoint)
    prior = (checkpoint or {}).get("extracted_segments") or []
    merged: dict[tuple[float, float, str], dict] = {
        (float(item["start"]), float(item["end"]), str(item["text"])): item
        for item in prior if isinstance(item, dict) and {"start", "end", "text"} <= item.keys()
    }
    for index, window in enumerate(windows):
        if index <= completed:
            continue
        for item in window:
            normalized = {"start": float(item["start"]), "end": float(item["end"]), "text": str(item["text"])}
            merged[(normalized["start"], normalized["end"], normalized["text"])] = normalized
        ordered = sorted(merged.values(), key=lambda item: (item["start"], item["end"], item["text"]))
        if save:
            save({
                "last_completed_window_index": index,
                "last_completed_timestamp_sec": float(window[-1]["end"]),
                "extracted_segments": ordered,
            })
    return sorted(merged.values(), key=lambda item: (item["start"], item["end"], item["text"]))


# ---- transcription ---------------------------------------------------------------------------
def _safe(message: str, limit: int = 300) -> str:
    return " ".join(_CONTROL.sub(" ", message).split())[-limit:]


def _transcribe(path: Path, sha256: str, settings: Settings) -> tuple[list[dict], str]:
    work = Path(tempfile.mkdtemp(prefix="contextvault-media-"))
    try:
        mp3 = work / f"{sha256}.mp3"
        try:
            # Absolute path so a file name starting with "-" can never be read as an ffmpeg option.
            audio.extract_audio(path.resolve(), mp3)
        except AudioExtractionError as exc:
            message = str(exc)
            if "ffmpeg was not found" in message:
                raise IngestionError(ErrorCode.DEPENDENCY_MISSING, message) from exc
            if any(hint in message.lower() for hint in _NO_AUDIO_HINTS):
                raise IngestionError(ErrorCode.EMPTY_CONTENT, "The file has no audio track to transcribe.") from exc
            raise IngestionError(
                ErrorCode.CORRUPT_FILE, f"ffmpeg could not read this audio/video file: {_safe(message)}"
            ) from exc
        log.info("Transcribing %s with Whisper '%s' (this can take a while)...", path.name, settings.whisper_model)
        try:
            transcript = transcription.transcribe_audio(mp3, settings)
        except RuntimeError as exc:
            if "Whisper is not installed" in str(exc):
                raise IngestionError(ErrorCode.DEPENDENCY_MISSING, str(exc)) from exc
            raise IngestionError(ErrorCode.EXTRACTION_FAILED, f"Transcription failed: {_safe(str(exc))}") from exc
        return transcript.segments, transcript.text
    finally:
        shutil.rmtree(work, ignore_errors=True)


def extract(path: Path, limits: SafetyLimits, ctx: ExtractionContext) -> ExtractionResult:
    settings = ctx.settings
    segments = load_cached_segments(settings, ctx.sha256)
    cached = segments is not None
    if cached:
        log.info("Using cached transcript for %s", path.name)
    else:
        segments, text = _transcribe(path, ctx.sha256, settings)
        store_cached_segments(settings, ctx.sha256, segments, text)  # also caches "no speech"

    if ctx.media_checkpoint is not None or ctx.save_media_checkpoint is not None:
        segments = merge_media_checkpoint(segments, ctx.media_checkpoint, ctx.save_media_checkpoint)
    windows = merge_segments(segments, settings.chunk_target_seconds, settings.chunk_overlap_seconds)
    if not windows:
        raise IngestionError(ErrorCode.EMPTY_CONTENT, "No speech was detected in the recording.")
    chunks = [(w["text"], Locator(time_start=float(w["start"]), time_end=float(w["end"]))) for w in windows]
    return ExtractionResult(
        units=[], chunks=chunks,
        metadata={"cached": cached, "segments": len(segments), "duration_seconds": float(windows[-1]["end"])},
    )
