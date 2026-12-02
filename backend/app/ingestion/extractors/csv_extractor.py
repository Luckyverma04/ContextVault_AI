"""CSV/TSV extractor: detects the encoding and delimiter, keeps column headers and row numbers.

Encoding: UTF-8 (with or without BOM), UTF-16 (BOM), then legacy cp1252/latin-1 (with a warning).
Delimiter: comma, semicolon, tab or pipe, chosen by which one splits the first rows into the
most consistent number of columns. Malformed quoting is parsed leniently and reported as a warning.
"""
from __future__ import annotations

import csv
import io
from collections import Counter
from pathlib import Path

from app.ingestion.extractors import ExtractionContext
from app.ingestion.extractors.txt_extractor import MAX_TEXT_BYTES, decode_bytes
from app.ingestion.models import ErrorCode, ExtractionResult, IngestionError
from app.ingestion.safety import SafetyLimits
from app.ingestion.tabular import (
    check_row_count, chunk_rows, clean_text, looks_like_header, unique_headers,
)

_DELIMITERS = (",", ";", "\t", "|")
_SAMPLE_CHARS = 64 * 1024
_SAMPLE_ROWS = 60
_FIELD_LIMIT = 16 * 1024 * 1024  # a single cell may be large (pasted text); csv's default is 128 KB


def sniff_delimiter(text: str, prefer_tab: bool = False) -> str:
    """The delimiter that splits the first rows into the most consistent column count (>= 2)."""
    sample = text[:_SAMPLE_CHARS]
    truncated = len(text) > _SAMPLE_CHARS
    order = ("\t", ",", ";", "|") if prefer_tab else _DELIMITERS
    best, best_score = order[0], (0.0, 0)
    for delimiter in order:
        try:
            reader = csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter)
            rows = [r for _, r in zip(range(_SAMPLE_ROWS + 1), reader) if r]
        except csv.Error:
            continue
        if truncated and len(rows) > 1:
            rows = rows[:-1]  # the last sampled row may be cut off mid-record
        rows = rows[:_SAMPLE_ROWS]
        if not rows:
            continue
        modal, freq = Counter(len(r) for r in rows).most_common(1)[0]
        if modal < 2:
            continue
        score = (freq / len(rows), modal)
        if score > best_score:  # strict '>' keeps the earlier candidate on ties
            best, best_score = delimiter, score
    return best


def _parse(text: str, delimiter: str, strict: bool) -> list[tuple[int, list[str]]]:
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=strict)
    rows: list[tuple[int, list[str]]] = []
    for number, record in enumerate(reader, start=1):
        if not number % 1024:
            check_row_count(number)
        if any(cell.strip() for cell in record):
            rows.append((number, record))
    check_row_count(len(rows))
    return rows


def extract(path: Path, limits: SafetyLimits, ctx: ExtractionContext) -> ExtractionResult:
    size = path.stat().st_size
    cap = min(limits.max_file_bytes, MAX_TEXT_BYTES)
    if size > cap:
        raise IngestionError(
            ErrorCode.FILE_TOO_LARGE, f"CSV file is {size / 1024**2:.1f} MB; the limit for CSV is {cap / 1024**2:.0f} MB."
        )
    text, encoding = decode_bytes(path.read_bytes())
    text = text.replace("\x00", "")
    warnings: list[str] = []
    if encoding not in ("utf-8", "utf-16"):
        warnings.append(f"Decoded as {encoding}; some characters may be wrong.")

    delimiter = sniff_delimiter(text, prefer_tab=path.suffix.lower() == ".tsv")
    previous_limit = csv.field_size_limit(_FIELD_LIMIT)
    try:
        try:
            records = _parse(text, delimiter, strict=True)
        except csv.Error:
            warnings.append("The CSV has malformed quoting; it was parsed leniently, so a few rows may be merged.")
            try:
                records = _parse(text, delimiter, strict=False)
            except csv.Error as exc:
                raise IngestionError(ErrorCode.CORRUPT_FILE, f"Could not parse the CSV: {exc}") from exc
    finally:
        csv.field_size_limit(previous_limit)

    if not records:
        raise IngestionError(ErrorCode.EMPTY_CONTENT, "The CSV contains no data.")

    cleaned = [(n, [clean_text(c) for c in cells], len(cells)) for n, cells in records]
    first_cells = cleaned[0][1]
    has_header = looks_like_header(first_cells, [c for _, c, _ in cleaned[1:21]])
    width = max(len(c) for _, c, _ in cleaned)
    while width > 1 and all(not (c[width - 1] if len(c) >= width else "") for _, c, _ in cleaned):
        width -= 1  # trailing columns that are empty in every row

    header = unique_headers(first_cells, width) if has_header else None
    body = cleaned[1:] if has_header else cleaned
    if not body:
        raise IngestionError(ErrorCode.EMPTY_CONTENT, "The CSV has a header row but no data rows.")

    expected = len(first_cells)
    if has_header:
        ragged = sum(1 for _, _, original in body if original != expected)
        if ragged:
            warnings.append(f"{ragged} row(s) have a different number of columns than the header.")
    if not has_header and len({original for _, _, original in body}) > 1:
        warnings.append("Rows have differing numbers of columns.")

    # Cells are padded/trimmed to `width` so every row aligns with the header names.
    rows = [(n, (cells + [""] * width)[:width]) for n, cells, _ in body]
    chunks = chunk_rows(rows, header, ctx.settings.chunk_target_chars)
    return ExtractionResult(
        units=[], chunks=chunks, warnings=warnings,
        metadata={"encoding": encoding, "delimiter": delimiter, "header": has_header, "rows": len(rows), "columns": width},
    )
