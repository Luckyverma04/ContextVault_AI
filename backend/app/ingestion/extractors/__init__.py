"""Extractor registry. An extractor is registered under the source type produced by
`app.ingestion.detect.detect_type` and has one of two shapes:

* `fn(path, limits) -> ExtractionResult`                 (TXT, PDF, DOCX)
* `fn(path, limits, ctx) -> ExtractionResult`            (CSV, XLSX, audio/video; `needs_context`)

Context-aware extractors get the settings (chunk sizes, Whisper options, cache folder) and the
file's SHA-256 through `ExtractionContext`. Always call them through `run_extractor`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from app.core.config import Settings
from app.ingestion.models import ExtractionResult
from app.ingestion.safety import SafetyLimits


@dataclass(frozen=True)
class ExtractionContext:
    settings: Settings
    sha256: str
    media_checkpoint: dict | None = None
    save_media_checkpoint: Callable[[dict], None] | None = None


Extractor = Callable[..., ExtractionResult]

_REGISTRY: dict[str, Extractor] = {}
_NEEDS_CONTEXT: set[str] = set()


def register(source_type: str, extractor: Extractor, needs_context: bool = False) -> None:
    _REGISTRY[source_type] = extractor
    if needs_context:
        _NEEDS_CONTEXT.add(source_type)
    else:
        _NEEDS_CONTEXT.discard(source_type)


def get_extractor(source_type: str) -> Optional[Extractor]:
    return _REGISTRY.get(source_type)


def supported_types() -> list[str]:
    return sorted(_REGISTRY)


def run_extractor(source_type: str, path: Path, limits: SafetyLimits, ctx: ExtractionContext) -> ExtractionResult:
    extractor = _REGISTRY[source_type]
    if source_type in _NEEDS_CONTEXT:
        return extractor(path, limits, ctx)
    return extractor(path, limits)


def _register_builtin() -> None:
    from app.ingestion.extractors import (
        csv_extractor, docx_extractor, media_extractor, pdf_extractor, txt_extractor, xlsx_extractor,
    )

    register("txt", txt_extractor.extract)
    register("pdf", pdf_extractor.extract)
    register("docx", docx_extractor.extract)
    register("csv", csv_extractor.extract, needs_context=True)
    register("xlsx", xlsx_extractor.extract, needs_context=True)
    for media_type in ("mp3", "wav", "mp4", "mov", "mkv", "webm"):
        register(media_type, media_extractor.extract, needs_context=True)


_register_builtin()
