"""Extractor registry. An extractor is `fn(path, limits) -> ExtractionResult` registered under
the source type produced by `app.ingestion.detect.detect_type`."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from app.ingestion.models import ExtractionResult
from app.ingestion.safety import SafetyLimits

Extractor = Callable[[Path, SafetyLimits], ExtractionResult]

_REGISTRY: dict[str, Extractor] = {}


def register(source_type: str, extractor: Extractor) -> None:
    _REGISTRY[source_type] = extractor


def get_extractor(source_type: str) -> Optional[Extractor]:
    return _REGISTRY.get(source_type)


def supported_types() -> list[str]:
    return sorted(_REGISTRY)


def _register_builtin() -> None:
    from app.ingestion.extractors import docx_extractor, pdf_extractor, txt_extractor

    register("txt", txt_extractor.extract)
    register("pdf", pdf_extractor.extract)
    register("docx", docx_extractor.extract)


_register_builtin()
