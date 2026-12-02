"""Plain-text extractor (also .md, .log, source code, ...). Handles BOMs and legacy encodings."""
from __future__ import annotations

from pathlib import Path

from app.ingestion.models import ErrorCode, ExtractionResult, IngestionError, Locator, TextUnit
from app.ingestion.safety import SafetyLimits


MAX_TEXT_BYTES = 64 * 1024**2  # a text file is read fully into memory; keep that bounded


def decode_bytes(raw: bytes) -> tuple[str, str]:
    """Decode text bytes; returns (text, encoding). UTF-8/UTF-16 first, then cp1252."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    try:
        return raw.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def extract(path: Path, limits: SafetyLimits) -> ExtractionResult:
    size = path.stat().st_size
    cap = min(limits.max_file_bytes, MAX_TEXT_BYTES)
    if size > cap:
        raise IngestionError(
            ErrorCode.FILE_TOO_LARGE, f"Text file is {size / 1024**2:.1f} MB; the limit for text is {cap / 1024**2:.0f} MB."
        )
    text, encoding = decode_bytes(path.read_bytes())
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    units: list[TextUnit] = []
    block: list[str] = []
    block_start = 0
    for number, line in enumerate(text.split("\n"), start=1):
        if line.strip():
            if not block:
                block_start = number
            block.append(line.rstrip())
        elif block:
            units.append(TextUnit("\n".join(block), Locator(line_start=block_start, line_end=number - 1)))
            block = []
    if block:
        units.append(TextUnit("\n".join(block), Locator(line_start=block_start, line_end=block_start + len(block) - 1)))

    if not units:
        raise IngestionError(ErrorCode.EMPTY_CONTENT, "The file contains no text.")
    warnings = [] if encoding in ("utf-8", "utf-16") else [f"Decoded as {encoding}; some characters may be wrong."]
    return ExtractionResult(units=units, warnings=warnings, metadata={"encoding": encoding})
