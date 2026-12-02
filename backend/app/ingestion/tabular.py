"""Shared helpers for CSV and XLSX ingestion.

Each chunk is a self-describing group of rows::

    Sheet: Sales
    Columns: Region | Product | Amount
    Row 2: Region: West; Product: Widget; Amount: 120
    Row 3: Region: East; Product: Gadget; Amount: 90

so a chunk retrieved on its own still says which sheet and which columns its values belong to.
Rows are never split across chunks (unless a single row is bigger than a whole chunk), and no
character overlap is used: a row is already a complete unit, and an overlap would cut cells in half.

"Row N" is the record number as a spreadsheet application shows it (the header is row 1 when it
is the first line), and blank rows keep their numbers, so citations match what the user sees.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Iterable, Optional, Sequence

from app.ingestion.chunker import _hard_split
from app.ingestion.models import ErrorCode, IngestionError, Locator

# One chunk per ~1200 chars means this is already ~thousands of embedding calls; refuse beyond it
# with a clear message instead of running for hours.
MAX_TABLE_ROWS = 100_000

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_NUMERIC = re.compile(r"^[-+]?[$€£₹¥]?\s?\d[\d,_ ]*(\.\d+)?\s?%?$|^[-+]?\.\d+$")


def clean_text(value: str) -> str:
    """Control characters removed, all whitespace (incl. line breaks inside a cell) collapsed."""
    return " ".join(_CONTROL.sub("", value).split())


def cell_text(value: Any) -> str:
    """Any spreadsheet/CSV cell value as clean display text ('' for empty)."""
    if value is None:
        return ""
    if isinstance(value, bool):  # before int: bool is an int subclass
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return str(value)
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else format(value, ".15g")
    if isinstance(value, _dt.datetime):
        return value.date().isoformat() if value.time() == _dt.time(0) else value.isoformat(sep=" ")
    if isinstance(value, (_dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, str):
        return clean_text(value)
    text = getattr(value, "text", None)  # openpyxl ArrayFormula etc.
    return clean_text(text if isinstance(text, str) else str(value))


def is_numeric(text: str) -> bool:
    return bool(_NUMERIC.match(text.strip()))


def looks_like_header(first: Sequence[str], following: Sequence[Sequence[str]]) -> bool:
    """Is `first` a header row? Header cells are mostly filled and textual (not numbers).
    Duplicate names are allowed (real headers have them); `unique_headers` disambiguates."""
    filled = [c for c in first if c]
    if not filled:
        return False
    if len(filled) < max(1, len(first) * 0.5):
        return False
    if any(is_numeric(c) for c in filled):
        return False
    return True  # an all-text table still counts as having a header, as in Excel tables


def unique_headers(first: Sequence[str], width: int) -> list[str]:
    """Header names padded to `width`: blanks become 'Column N', duplicates get ' (2)', ' (3)'."""
    names: list[str] = []
    seen: dict[str, int] = {}
    for i in range(width):
        name = first[i] if i < len(first) and first[i] else f"Column {i + 1}"
        key = name.lower()
        seen[key] = seen.get(key, 0) + 1
        names.append(name if seen[key] == 1 else f"{name} ({seen[key]})")
    return names


def _row_line(number: int, cells: Sequence[str], names: Optional[Sequence[str]]) -> str:
    pairs: list[str] = []
    for i, value in enumerate(cells):
        if not value:
            continue
        label = names[i] if names and i < len(names) else f"Column {i + 1}"
        pairs.append(f"{label}: {value}")
    return f"Row {number}: " + "; ".join(pairs)


def chunk_rows(
    rows: Iterable[tuple[int, Sequence[str]]],
    header: Optional[Sequence[str]],
    target_chars: int,
    sheet: Optional[str] = None,
) -> list[tuple[str, Locator]]:
    """Group `(row_number, cells)` into header-preserving chunks of about `target_chars`.

    `header` is the (already de-duplicated) column names, or None when the table has none.
    Rows with no non-empty cell are skipped by the caller. Returns `(text, Locator)` pieces.
    """
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    sheet_label = clean_text(sheet) if sheet else None
    lines: list[str] = []
    if sheet_label:
        lines.append(f"Sheet: {sheet_label}")
    if header:
        columns = "Columns: " + " | ".join(header)
        lines.append(columns if len(columns) <= max(target_chars // 3, 80) else columns[: max(target_chars // 3, 80)] + "…")
    preamble = "\n".join(lines)
    base = len(preamble) + (1 if preamble else 0)

    chunks: list[tuple[str, Locator]] = []
    buf: list[str] = []
    first_row = last_row = 0
    size = base

    def flush() -> None:
        nonlocal buf, size
        if buf:
            body = "\n".join(buf)
            chunks.append((f"{preamble}\n{body}" if preamble else body,
                           Locator(sheet=sheet_label, row_start=first_row, row_end=last_row)))
        buf, size = [], base

    for number, cells in rows:
        line = _row_line(number, cells, header)
        if base + len(line) > target_chars:
            # Oversized row: close what we have, then emit the row alone, split if it must be.
            flush()
            limit = max(target_chars - base, target_chars // 2, 1)
            for part in ([line] if len(line) <= limit else _hard_split(line, limit)):
                text = f"{preamble}\n{part}" if preamble else part
                chunks.append((text, Locator(sheet=sheet_label, row_start=number, row_end=number)))
            continue
        if buf and size + 1 + len(line) > target_chars:
            flush()
        if not buf:
            first_row = number
        buf.append(line)
        last_row = number
        size += len(line) + 1
    flush()
    return chunks


def check_row_count(count: int) -> None:
    if count > MAX_TABLE_ROWS:
        raise IngestionError(
            ErrorCode.LIMIT_EXCEEDED,
            f"The table has more than {MAX_TABLE_ROWS:,} rows; split it into smaller files.",
        )
