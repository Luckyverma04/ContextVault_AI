"""Split extracted text units (pages, paragraphs, line blocks) into overlapping chunks.

Sizes are in characters. Chunks end at paragraph or sentence/word boundaries where possible,
and each chunk keeps a `Locator` spanning the units it was built from.
"""
from __future__ import annotations

import re
from typing import Sequence

from app.ingestion.models import Locator, TextUnit

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


def _hard_split(text: str, limit: int) -> list[str]:
    """Break one oversized paragraph at sentence ends, then at spaces, then anywhere."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            head, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                pieces.append(current)
                current = ""
            if head:
                pieces.append(head)
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Last ~`overlap` characters of `text`, starting on a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail


def chunk_units(units: Sequence[TextUnit], target_chars: int = 1200, overlap_chars: int = 150) -> list[tuple[str, Locator]]:
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    if not 0 <= overlap_chars < target_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than target_chars")

    # Flatten to pieces that individually fit the target, keeping their locator.
    pieces: list[tuple[str, Locator]] = []
    for unit in units:
        text = unit.text.strip()
        if not text:
            continue
        for part in ([text] if len(text) <= target_chars else _hard_split(text, target_chars)):
            pieces.append((part, unit.locator))

    chunks: list[tuple[str, Locator]] = []
    buf: list[str] = []
    loc: Locator | None = None
    size = 0
    carried = 0  # characters at the start of `buf` that are overlap from the previous chunk

    def flush() -> None:
        nonlocal buf, loc, size, carried
        text = "\n\n".join(buf).strip()
        chunks.append((text, loc or Locator()))
        seed = _tail(text, overlap_chars)
        buf, size = ([seed] if seed else []), len(seed)
        carried = len(seed)
        loc = None  # the overlap seed does not widen the next locator

    for text, locator in pieces:
        added = len(text) + (2 if buf else 0)
        if buf and size + added > target_chars and size > carried:
            flush()
            added = len(text) + (2 if buf else 0)
            if size + added > target_chars:  # overlap seed + piece too big: drop the seed
                buf, size, carried = [], 0, 0
                added = len(text)
        buf.append(text)
        size += added
        loc = locator if loc is None else loc.merge(locator)
    if buf and size > carried:
        chunks.append(("\n\n".join(buf).strip(), loc or Locator()))
    return chunks
