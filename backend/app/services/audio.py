"""Step 1: extract audio from video files with FFmpeg."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm")


class AudioExtractionError(RuntimeError):
    pass


def extract_audio(src: Path, dst: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Convert `src` to a 16 kHz mono MP3 at `dst` (the format Whisper works best with)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin, "-y", "-i", str(src), "-hide_banner", "-loglevel", "error",
           "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", str(dst)]
    try:
        result = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as exc:
        raise AudioExtractionError(
            "ffmpeg was not found. Install FFmpeg and make sure it is on your PATH."
        ) from exc
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").replace(str(src), src.name).replace(str(dst), dst.name)
        raise AudioExtractionError(f"ffmpeg failed for {src.name}: {detail[:450]}")
    return dst


def extract_all(videos_dir: Path, audios_dir: Path) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Extract audio for every video in `videos_dir`. Returns (succeeded, failed)."""
    if not videos_dir.is_dir():
        raise AudioExtractionError(f"Videos folder not found: {videos_dir}")
    done: list[Path] = []
    failed: list[tuple[Path, str]] = []
    for video in sorted(videos_dir.iterdir()):
        if video.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        target = audios_dir / f"{video.stem}.mp3"
        try:
            log.info("Extracting audio: %s", video.name)
            done.append(extract_audio(video, target))
        except AudioExtractionError as exc:
            log.error("%s", exc)
            failed.append((video, str(exc)))
    return done, failed
