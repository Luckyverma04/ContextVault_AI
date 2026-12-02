"""Generic data models shared by every extractor, the manifest and the index.

Nothing here imports from the rest of the app, so any module can use these types.
"""
from __future__ import annotations

import enum
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


class FileStatus(str, enum.Enum):
    PENDING = "pending"
    INDEXED = "indexed"
    DUPLICATE = "duplicate"   # same SHA-256 as an already indexed file; not indexed again
    SKIPPED = "skipped"       # intentionally not processed (e.g. unsupported type)
    FAILED = "failed"


class ErrorCode(str, enum.Enum):
    NOT_FOUND = "not_found"
    UNSAFE_PATH = "unsafe_path"
    FILE_TOO_LARGE = "file_too_large"
    EMPTY_FILE = "empty_file"
    EMPTY_CONTENT = "empty_content"           # opened fine but no extractable text
    UNSUPPORTED_TYPE = "unsupported_type"
    CORRUPT_FILE = "corrupt_file"
    ENCRYPTED = "encrypted"
    ARCHIVE_BOMB = "archive_bomb"
    LIMIT_EXCEEDED = "limit_exceeded"
    DEPENDENCY_MISSING = "dependency_missing"
    EXTRACTION_FAILED = "extraction_failed"
    EMBEDDING_FAILED = "embedding_failed"


class IngestionError(Exception):
    """An expected, user-explainable failure. Carries a stable machine-readable code."""

    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Locator:
    """Where inside a file a chunk came from. Every field is optional."""

    page_start: Optional[int] = None
    page_end: Optional[int] = None
    para_start: Optional[int] = None
    para_end: Optional[int] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    section: Optional[str] = None
    # Phase 2B: spreadsheets (CSV rows / XLSX sheet + rows) and audio/video timestamps (seconds).
    sheet: Optional[str] = None
    row_start: Optional[int] = None
    row_end: Optional[int] = None
    time_start: Optional[float] = None
    time_end: Optional[float] = None

    @staticmethod
    def _span(a: Optional[int], b: Optional[int]) -> str:
        return str(a) if b is None or a == b else f"{a}-{b}"

    @staticmethod
    def _row_span(a: int, b: Optional[int]) -> str:
        return str(a) if b is None or a == b else f"{a}\u2013{b}"  # en dash: "rows 2–15"

    @staticmethod
    def _clock(seconds: float) -> str:
        total = int(seconds)
        hours, rest = divmod(total, 3600)
        minutes, secs = divmod(rest, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"

    @property
    def label(self) -> str:
        parts: list[str] = []
        if self.page_start is not None:
            single = self.page_end in (None, self.page_start)
            parts.append(("p. " if single else "pp. ") + self._span(self.page_start, self.page_end))
        if self.para_start is not None:
            parts.append("¶ " + self._span(self.para_start, self.para_end))
        if self.line_start is not None:
            parts.append("lines " + self._span(self.line_start, self.line_end))
        if self.sheet or self.row_start is not None:
            cell_parts: list[str] = []
            if self.sheet:
                cell_parts.append(self.sheet)
            if self.row_start is not None:
                single = self.row_end in (None, self.row_start)
                cell_parts.append(("row " if single else "rows ") + self._row_span(self.row_start, self.row_end))
            parts.append(" \u00b7 ".join(cell_parts))  # "Sheet1 · rows 2–15"
        if self.time_start is not None:
            end = self.time_end if self.time_end is not None else self.time_start
            parts.append(f"{self._clock(self.time_start)} - {self._clock(end)}")
        if self.section:
            parts.append(f"§ {self.section}")
        return ", ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "Locator":
        data = data or {}
        known = {f for f in cls.__dataclass_fields__}  # ignore unknown keys from newer versions
        return cls(**{k: v for k, v in data.items() if k in known})

    def merge(self, other: "Locator") -> "Locator":
        """Smallest locator covering both (used when a chunk spans several units)."""

        def lo(a, b):
            vals = [v for v in (a, b) if v is not None]
            return min(vals) if vals else None

        def hi(a, b):
            vals = [v for v in (a, b) if v is not None]
            return max(vals) if vals else None

        return Locator(
            page_start=lo(self.page_start, other.page_start),
            page_end=hi(self.page_end or self.page_start, other.page_end or other.page_start),
            para_start=lo(self.para_start, other.para_start),
            para_end=hi(self.para_end or self.para_start, other.para_end or other.para_start),
            line_start=lo(self.line_start, other.line_start),
            line_end=hi(self.line_end or self.line_start, other.line_end or other.line_start),
            section=self.section or other.section,
            sheet=self.sheet or other.sheet,
            row_start=lo(self.row_start, other.row_start),
            row_end=hi(self.row_end or self.row_start, other.row_end or other.row_start),
            time_start=lo(self.time_start, other.time_start),
            time_end=hi(self.time_end if self.time_end is not None else self.time_start,
                        other.time_end if other.time_end is not None else other.time_start),
        )


@dataclass(frozen=True)
class TextUnit:
    """One natural piece of extracted text (a page, a paragraph, a block of lines)."""

    text: str
    locator: Locator = field(default_factory=Locator)


@dataclass
class ExtractionResult:
    units: list[TextUnit]
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Extractors that must control chunk boundaries themselves (header-preserving row groups,
    # timestamp windows) return finished `(text, locator)` pieces here; the generic character
    # chunker is then skipped. `units` stays empty for them.
    chunks: Optional[list[tuple[str, Locator]]] = None

    @property
    def total_chars(self) -> int:
        if self.chunks is not None:
            return sum(len(text) for text, _ in self.chunks)
        return sum(len(u.text) for u in self.units)


# Uploaded audio/video are indexed under a coarse kind so citations use timestamps (legacy video
# records already use "video"). The manifest keeps the precise detected format (mp4, wav, ...).
AUDIO_TYPES = frozenset({"mp3", "wav"})
VIDEO_TYPES = frozenset({"mp4", "mov", "mkv", "webm"})
TIMED_KINDS = frozenset({"audio", "video"})


def record_kind(detected_type: str) -> str:
    """The `source_type` stored on index records for a detected file type."""
    if detected_type in AUDIO_TYPES:
        return "audio"
    if detected_type in VIDEO_TYPES:
        return "video"
    return detected_type


@dataclass
class Chunk:
    """A searchable passage of a file. Converted to an index record by `to_record`."""

    file_id: str
    root_file_id: str
    source_type: str
    title: str
    text: str
    locator: Locator
    ordinal: int  # position within its file

    @property
    def chunk_key(self) -> str:
        return f"{self.file_id}:{self.ordinal}"

    def to_record(self, chunk_id: int) -> dict[str, Any]:
        """Index record. Legacy keys (`title`, `number`, `start`, `end`, `text`, `chunk_id`) are
        always present so v1 code paths (and answer_question) keep working unchanged."""
        timed = self.locator.time_start is not None
        start = float(self.locator.time_start) if timed else 0.0
        end = float(self.locator.time_end if self.locator.time_end is not None else start) if timed else 0.0
        return {
            "chunk_id": chunk_id,
            "title": self.title,
            "number": self.title,
            "start": start,
            "end": end,
            "text": self.text,
            "chunk_key": self.chunk_key,
            "file_id": self.file_id,
            "root_file_id": self.root_file_id,
            "source_type": self.source_type,
            "locator": self.locator.to_dict(),
        }


def new_file_id() -> str:
    return uuid.uuid4().hex


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class FileNode:
    """One file known to the system. Roots have `parent_file_id=None` and `depth=0`;
    Phase 2C attaches extracted children using the same fields."""

    file_id: str
    root_file_id: str
    name: str
    source_path: str
    source_type: str
    size_bytes: int
    sha256: str
    status: FileStatus
    parent_file_id: Optional[str] = None
    depth: int = 0
    chunk_count: int = 0
    error_code: Optional[ErrorCode] = None
    error_message: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    ingested_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["error_code"] = self.error_code.value if self.error_code else None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FileNode":
        data = dict(data)
        data["status"] = FileStatus(data["status"])
        code = data.get("error_code")
        data["error_code"] = ErrorCode(code) if code else None
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})
