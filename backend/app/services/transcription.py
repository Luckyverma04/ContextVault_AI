"""Step 2: transcribe audio with Whisper. Whisper is imported lazily because it is heavy
and only needed for this step."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from app.core.config import Settings
from app.services.transcripts import Transcript, save_transcript, title_and_number

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model(name: str):
    try:
        import whisper  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Whisper is not installed. Run: pip install -r requirements-whisper.txt"
        ) from exc
    log.info("Loading Whisper model '%s' (first load can take a while)...", name)
    return whisper.load_model(name)


def transcribe_audio(audio_path: Path, settings: Settings) -> Transcript:
    model = _load_model(settings.whisper_model)
    device = getattr(model, "device", None)
    use_fp16 = getattr(device, "type", "") == "cuda"
    options = {"fp16": use_fp16, "task": settings.whisper_task}
    if settings.whisper_language:
        options["language"] = settings.whisper_language
    result = model.transcribe(str(audio_path), **options)
    title, number = title_and_number(audio_path)
    segments = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
        for s in result["segments"]
        if s["text"].strip()
    ]
    return Transcript(title=title, number=number, segments=segments, text=result.get("text", "").strip())


def transcribe_all(settings: Settings, force: bool = False) -> list[Path]:
    """Transcribe every MP3 in the audios folder. Existing transcripts are skipped unless `force`."""
    if not settings.audios_dir.is_dir():
        raise FileNotFoundError(f"Audios folder not found: {settings.audios_dir}")
    written: list[Path] = []
    for audio in sorted(settings.audios_dir.glob("*.mp3")):
        out = settings.transcripts_dir / f"{audio.stem}.json"
        if out.exists() and not force:
            log.info("Skipping %s (transcript exists; use --force to redo)", audio.name)
            continue
        log.info("Transcribing %s", audio.name)
        written.append(save_transcript(transcribe_audio(audio, settings), settings.transcripts_dir))
    return written
