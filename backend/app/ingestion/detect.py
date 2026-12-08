"""Content-based file type detection. Magic bytes win over the file extension.

Returns a short type name: pdf, docx, xlsx, pptx, zip, txt, csv, mp3, wav, mp4, mov, mkv, webm,
png, jpeg, ..., or `unknown`. Types that cannot be extracted yet are still *detected* so users get
a precise message.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

EXTRACTABLE_UPLOAD_EXTENSIONS = frozenset({
    ".pdf", ".docx", ".doc", ".txt", ".md", ".csv", ".xlsx", ".xls", ".json", ".rtf",
})
VIDEO_MEDIA_EXTENSIONS = frozenset({
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg",
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac",
})


def validate_upload_extension(filename: str, *, allow_video: bool = False) -> None:
    """Enforce file-first default uploads unless explicit `allow_video` opt-in is enabled."""
    suffix = Path(filename or "").suffix.lower()
    if suffix in VIDEO_MEDIA_EXTENSIONS:
        if not allow_video:
            raise ValueError(
                "Video & media uploads are disabled by default to save storage and processing time. "
                "Enable 'Allow Video Upload' to upload video/media files."
            )
        return
    if suffix not in EXTRACTABLE_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix or 'unknown'}'. "
            "Supported document formats: PDF, DOCX, DOC, TXT, MD, CSV, XLSX, XLS, JSON, RTF."
        )


_SIGNATURES: list[tuple[bytes, int, str]] = [
    (b"\x89PNG\r\n\x1a\n", 0, "png"),
    (b"\xff\xd8\xff", 0, "jpeg"),
    (b"GIF87a", 0, "gif"),
    (b"GIF89a", 0, "gif"),
    (b"ID3", 0, "mp3"),
    (b"\xff\xfb", 0, "mp3"),
    (b"\xff\xf3", 0, "mp3"),
    (b"\xff\xf2", 0, "mp3"),
    (b"\xff\xe3", 0, "mp3"),
    (b"\xff\xfa", 0, "mp3"),
    (b"\x1f\x8b", 0, "gzip"),
    (b"7z\xbc\xaf\x27\x1c", 0, "7z"),
    (b"Rar!\x1a\x07", 0, "rar"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", 0, "ole"),   # legacy .doc/.xls/.ppt
    (b"ftypqt  ", 4, "mov"),
    (b"ftyp", 4, "mp4"),
]
_OOXML_MARKERS = {"word/document.xml": "docx", "xl/workbook.xml": "xlsx", "ppt/presentation.xml": "pptx"}
_TABULAR_EXTS = {".csv": "csv", ".tsv": "csv"}
_BOM_UTF16 = (b"\xff\xfe", b"\xfe\xff")
HEAD_BYTES = 8192


def _read_head(path: Path, n: int = HEAD_BYTES) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(n)


def _looks_like_text(head: bytes) -> bool:
    if head.startswith(_BOM_UTF16):
        return True
    if b"\x00" in head:
        return False
    sample = head
    # The 8 KB cut may land mid-character; trim up to 3 trailing bytes before decoding.
    for trim in range(0, 4):
        try:
            sample[: len(sample) - trim].decode("utf-8")
            return True
        except UnicodeDecodeError:
            continue
    # Not valid UTF-8: accept legacy 8-bit text (cp1252-style) if control chars are rare.
    controls = sum(1 for b in head if b < 9 or (13 < b < 32))
    return controls / max(len(head), 1) < 0.02


def detect_type(path: Path) -> str:
    """Detect a file's real type from its bytes (extension only breaks ties for text)."""
    head = _read_head(path)
    if not head:
        return "empty"
    if b"%PDF-" in head[:1024]:
        return "pdf"
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        try:
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
        except (zipfile.BadZipFile, OSError):
            return "zip"
        for marker, kind in _OOXML_MARKERS.items():
            if marker in names:
                return kind
        return "zip"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"\x1a\x45\xdf\xa3":  # EBML container: Matroska or WebM (the DocType says which)
        return "webm" if b"webm" in head[:64] else "mkv"
    for magic, offset, kind in _SIGNATURES:
        if head[offset : offset + len(magic)] == magic:
            return kind
    if _looks_like_text(head):
        return _TABULAR_EXTS.get(path.suffix.lower(), "txt")
    return "unknown"
