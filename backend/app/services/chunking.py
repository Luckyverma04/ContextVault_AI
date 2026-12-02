"""Step 3: merge short Whisper segments into larger, overlapping windows.

Raw Whisper segments are only a few seconds long, which is too little context for good
retrieval. Windows of roughly `target_seconds` give the embedding model enough text, and
the `overlap_seconds` overlap stops an answer from being split across a boundary.
Timestamps stay accurate because each window keeps the start of its first segment and the
end of its last segment.
"""
from __future__ import annotations

from typing import Sequence


def merge_segments(
    segments: Sequence[dict],
    target_seconds: float = 45.0,
    overlap_seconds: float = 10.0,
) -> list[dict]:
    if target_seconds <= 0:
        raise ValueError("target_seconds must be positive")
    if not 0 <= overlap_seconds < target_seconds:
        raise ValueError("overlap_seconds must be >= 0 and smaller than target_seconds")

    segs = sorted(
        (s for s in segments if str(s.get("text", "")).strip()),
        key=lambda s: s["start"],
    )
    chunks: list[dict] = []
    i, n = 0, len(segs)
    while i < n:
        start = segs[i]["start"]
        j, texts = i, []
        end = start
        while j < n:
            texts.append(str(segs[j]["text"]).strip())
            end = segs[j]["end"]
            j += 1
            if end - start >= target_seconds:
                break
        chunks.append({"start": start, "end": end, "text": " ".join(texts)})
        if j >= n:
            break
        # Step back so the next window re-includes ~overlap_seconds of context,
        # but always advance by at least one segment so we cannot loop forever.
        k = j
        while k - 1 > i and segs[k - 1]["start"] >= end - overlap_seconds:
            k -= 1
        i = k
    return chunks
