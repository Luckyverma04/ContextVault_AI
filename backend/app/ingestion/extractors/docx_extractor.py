"""DOCX text extractor: body paragraphs and tables in document order, with heading context."""
from __future__ import annotations

from pathlib import Path

from app.ingestion.models import ErrorCode, ExtractionResult, IngestionError, Locator, TextUnit
from app.ingestion.safety import SafetyLimits, check_zip_bomb


def extract(path: Path, limits: SafetyLimits) -> ExtractionResult:
    check_zip_bomb(path, limits)  # before python-docx decompresses anything
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise IngestionError(
            ErrorCode.DEPENDENCY_MISSING, "DOCX support needs python-docx: pip install -r backend/requirements.txt"
        ) from exc

    try:
        document = docx.Document(str(path))
        body = document.element.body
        units: list[TextUnit] = []
        section: str | None = None
        para_no = 0
        for child in body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                paragraph = Paragraph(child, document)
                text = paragraph.text.strip()
                if not text:
                    continue
                para_no += 1
                style = (paragraph.style.name if paragraph.style is not None else "") or ""
                if style.lower().startswith(("heading", "title")):
                    section = text[:80]
                units.append(TextUnit(text, Locator(para_start=para_no, para_end=para_no, section=section)))
            elif tag == "tbl":
                table = Table(child, document)
                rows = []
                for row in table.rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        value = " ".join(cell.text.split())
                        if value and (not cells or cells[-1] != value):  # merged cells repeat their text
                            cells.append(value)
                    if cells:
                        rows.append(" | ".join(cells))
                if rows:
                    para_no += 1
                    units.append(TextUnit("\n".join(rows), Locator(para_start=para_no, para_end=para_no, section=section)))
    except IngestionError:
        raise
    except Exception as exc:  # python-docx raises many unrelated types on malformed input
        raise IngestionError(ErrorCode.CORRUPT_FILE, f"Could not read the DOCX: {type(exc).__name__}: {exc}") from exc

    if not units:
        raise IngestionError(ErrorCode.EMPTY_CONTENT, "The document contains no text.")
    return ExtractionResult(units=units, metadata={"paragraphs": para_no})
