"""Read/write transcripts in the same JSON shape the original prototype used, so existing
files in `jsons/` keep working."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class Transcript:
    title: str          # e.g. "video_01"
    number: str         # e.g. "01"
    segments: list[dict]  # each: {"start": float, "end": float, "text": str}
    text: str = ""


def title_and_number(path: Path) -> tuple[str, str]:
    """`video_01.mp3` -> ("video_01", "01"). Falls back to the title when no number is present."""
    title = path.stem
    match = re.search(r"(\d+)$", title)
    return title, (match.group(1) if match else title)


def save_transcript(transcript: Transcript, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "chunks": [
            {
                "number": transcript.number,
                "title": transcript.title,
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            }
            for seg in transcript.segments
        ],
        "text": transcript.text,
    }
    path = out_dir / f"{transcript.title}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")
    return path


def load_transcripts(directory: Path) -> list[Transcript]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Transcripts folder not found: {directory}")
    result: list[Transcript] = []
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks: Iterable[dict] = data.get("chunks", [])
        if not chunks:
            continue
        first = chunks[0]
        result.append(
            Transcript(
                title=first.get("title", path.stem),
                number=str(first.get("number", path.stem)),
                segments=[
                    {"start": float(c["start"]), "end": float(c["end"]), "text": c["text"]}
                    for c in chunks
                ],
                text=data.get("text", ""),
            )
        )
    return result
