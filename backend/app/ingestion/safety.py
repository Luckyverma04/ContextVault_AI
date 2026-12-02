"""Safety layer: limits, hashing, filename/path sanitising and archive-bomb checks.

All checks are Windows-aware (reserved device names, backslashes, drive letters, UNC paths,
trailing dots/spaces) so a file name that is harmless on Linux cannot misbehave on Windows.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from app.core.config import Settings
from app.ingestion.models import ErrorCode, IngestionError

_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
MAX_NAME_LENGTH = 150


@dataclass(frozen=True)
class SafetyLimits:
    max_depth: int = 3
    max_files_per_root: int = 200
    max_expanded_bytes: int = 2 * 1024**3
    max_compression_ratio: float = 100.0
    max_file_bytes: int = 512 * 1024**2

    @classmethod
    def from_settings(cls, settings: Settings) -> "SafetyLimits":
        return cls(
            max_depth=settings.max_nesting_depth,
            max_files_per_root=settings.max_files_per_root,
            max_expanded_bytes=settings.max_expanded_bytes,
            max_compression_ratio=settings.max_compression_ratio,
            max_file_bytes=settings.max_file_bytes,
        )


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sanitize_filename(name: str, fallback: str = "file") -> str:
    """Make `name` a single safe path component on any OS (never empty, never a device name)."""
    name = name.replace("\\", "/").split("/")[-1]          # drop any directory part
    name = _ILLEGAL.sub("_", name).strip(" .")             # Windows forbids trailing dots/spaces
    if not name:
        name = fallback
    stem, dot, ext = name.partition(".")
    if stem.upper() in _RESERVED:
        stem = f"_{stem}"
    name = stem + dot + ext
    if len(name) > MAX_NAME_LENGTH:
        base, dot, ext = name.rpartition(".")
        if dot and len(ext) <= 10:
            name = base[: MAX_NAME_LENGTH - len(ext) - 1] + "." + ext
        else:
            name = name[:MAX_NAME_LENGTH]
    return name


def safe_join(base: Path, relative: str) -> Path:
    """Join an untrusted relative path (e.g. an archive member name) under `base`.

    Rejects absolute paths, drive letters, UNC paths, `..` segments and NUL bytes.
    """
    if "\x00" in relative:
        raise IngestionError(ErrorCode.UNSAFE_PATH, "Path contains a NUL byte.")
    normalised = relative.replace("\\", "/")
    win, posix = PureWindowsPath(relative), PurePosixPath(normalised)
    if win.is_absolute() or win.drive or win.root or posix.is_absolute() or normalised.startswith("//"):
        raise IngestionError(ErrorCode.UNSAFE_PATH, f"Absolute path not allowed: {relative!r}")
    parts = [p for p in posix.parts if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise IngestionError(ErrorCode.UNSAFE_PATH, f"Path traversal not allowed: {relative!r}")
    if not parts:
        raise IngestionError(ErrorCode.UNSAFE_PATH, "Empty path.")
    target = base.joinpath(*(sanitize_filename(p) for p in parts))
    base_resolved = base.resolve()
    resolved = target.resolve()
    if base_resolved != resolved and base_resolved not in resolved.parents:
        raise IngestionError(ErrorCode.UNSAFE_PATH, f"Path escapes the target folder: {relative!r}")
    return target


def check_depth(depth: int, limits: SafetyLimits) -> None:
    if depth > limits.max_depth:
        raise IngestionError(ErrorCode.LIMIT_EXCEEDED, f"Nesting deeper than {limits.max_depth} levels.")


def check_file_size(size: int, limits: SafetyLimits) -> None:
    if size > limits.max_file_bytes:
        raise IngestionError(
            ErrorCode.FILE_TOO_LARGE,
            f"File is {size / 1024**2:.1f} MB; the limit is {limits.max_file_bytes / 1024**2:.0f} MB.",
        )


def check_zip_bomb(path: Path, limits: SafetyLimits) -> None:
    """Reject ZIP-based files (also DOCX/XLSX/PPTX) whose *declared* sizes are abusive.

    Checks entry count, total expanded size and compression ratio (overall and per entry).
    Python's zipfile never reads more than an entry's declared size, so these declared values
    are an effective bound on what a later extractor can decompress.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise IngestionError(ErrorCode.CORRUPT_FILE, f"Not a valid ZIP container: {exc}") from exc
    if len(infos) > limits.max_files_per_root:
        raise IngestionError(
            ErrorCode.LIMIT_EXCEEDED,
            f"Archive has {len(infos)} entries; the limit is {limits.max_files_per_root}.",
        )
    total = sum(i.file_size for i in infos)
    if total > limits.max_expanded_bytes:
        raise IngestionError(
            ErrorCode.ARCHIVE_BOMB,
            f"Expands to {total / 1024**3:.2f} GB; the limit is {limits.max_expanded_bytes / 1024**3:.2f} GB.",
        )
    for info in infos:
        # tiny entries can show huge ratios legitimately (e.g. an empty XML part), so ignore < 1 MB
        if info.file_size > 1024**2 and info.file_size / max(info.compress_size, 1) > limits.max_compression_ratio:
            raise IngestionError(
                ErrorCode.ARCHIVE_BOMB,
                f"Entry {info.filename!r} exceeds the {limits.max_compression_ratio:.0f}:1 compression-ratio limit.",
            )
    compressed = sum(i.compress_size for i in infos)
    if total > 1024**2 and total / max(compressed, 1) > limits.max_compression_ratio:
        raise IngestionError(
            ErrorCode.ARCHIVE_BOMB,
            f"Overall compression ratio exceeds {limits.max_compression_ratio:.0f}:1.",
        )
