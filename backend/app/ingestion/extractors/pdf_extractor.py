"""PDF text extractor (text layer only; scanned PDFs need OCR, which arrives in Phase 2D)."""
from __future__ import annotations

from pathlib import Path

from app.ingestion.models import ErrorCode, ExtractionResult, IngestionError, Locator, TextUnit
from app.ingestion.safety import SafetyLimits

MAX_PAGES = 5000


def extract(path: Path, limits: SafetyLimits) -> ExtractionResult:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise IngestionError(
            ErrorCode.DEPENDENCY_MISSING, "PDF support needs pypdf: pip install -r backend/requirements.txt"
        ) from exc

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")  # many PDFs are "encrypted" with an empty user password
            except Exception as exc:  # missing crypto backend or unsupported scheme
                raise IngestionError(ErrorCode.ENCRYPTED, f"Encrypted PDF could not be opened: {exc}") from exc
            if not unlocked:
                raise IngestionError(ErrorCode.ENCRYPTED, "The PDF is password-protected.")
        page_count = len(reader.pages)
        if page_count > MAX_PAGES:
            raise IngestionError(ErrorCode.LIMIT_EXCEEDED, f"PDF has {page_count} pages; the limit is {MAX_PAGES}.")

        units: list[TextUnit] = []
        warnings: list[str] = []
        blank_pages = 0
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").replace("\x00", "").strip()
            except Exception as exc:  # one bad page must not lose the whole document
                warnings.append(f"Page {number} could not be read ({type(exc).__name__}).")
                continue
            if text:
                units.append(TextUnit(text, Locator(page_start=number, page_end=number)))
            else:
                blank_pages += 1
    except IngestionError:
        raise
    except (PyPdfError, ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise IngestionError(ErrorCode.CORRUPT_FILE, f"Could not read the PDF: {exc}") from exc

    if not units:
        raise IngestionError(
            ErrorCode.EMPTY_CONTENT,
            "No extractable text found. This looks like a scanned/image-only PDF (OCR is not enabled yet).",
        )
    if blank_pages:
        warnings.append(f"{blank_pages} page(s) had no extractable text (images or blank).")
    return ExtractionResult(units=units, warnings=warnings, metadata={"pages": page_count})
