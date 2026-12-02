import pytest

from app.ingestion.extractors import get_extractor, supported_types
from app.ingestion.extractors import pdf_extractor, txt_extractor
from app.ingestion.models import ErrorCode, IngestionError
from app.ingestion.safety import SafetyLimits
from tests.ingest_helpers import make_pdf, write_docx, write_pdf, write_zip

LIMITS = SafetyLimits()


def code_of(fn, *args):
    with pytest.raises(IngestionError) as info:
        fn(*args)
    return info.value.code


def test_registry_has_phase_2a_and_2b_types():
    assert supported_types() == ["csv", "docx", "mkv", "mov", "mp3", "mp4", "pdf", "txt", "wav", "webm", "xlsx"]
    assert get_extractor("png") is None and get_extractor("pptx") is None and get_extractor("zip") is None


# ---- TXT -----------------------------------------------------------------------------------
def test_txt_blocks_and_line_locators(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("first line\nsecond line\n\n\nthird block\n", encoding="utf-8")
    r = txt_extractor.extract(p, LIMITS)
    assert [u.text for u in r.units] == ["first line\nsecond line", "third block"]
    assert (r.units[0].locator.line_start, r.units[0].locator.line_end) == (1, 2)
    assert (r.units[1].locator.line_start, r.units[1].locator.line_end) == (5, 5)


def test_txt_windows_line_endings(tmp_path):
    p = tmp_path / "w.txt"
    p.write_bytes(b"one\r\ntwo\r\n\r\nthree\r\n")
    assert [u.text for u in txt_extractor.extract(p, LIMITS).units] == ["one\ntwo", "three"]


def test_txt_encodings(tmp_path):
    (tmp_path / "bom.txt").write_bytes(b"\xef\xbb\xbfhello")
    assert txt_extractor.extract(tmp_path / "bom.txt", LIMITS).units[0].text == "hello"  # BOM stripped
    (tmp_path / "u16.txt").write_bytes("héllo wörld".encode("utf-16"))
    assert txt_extractor.extract(tmp_path / "u16.txt", LIMITS).units[0].text == "héllo wörld"
    (tmp_path / "hi.txt").write_text("नमस्ते दुनिया", encoding="utf-8")
    assert txt_extractor.extract(tmp_path / "hi.txt", LIMITS).units[0].text == "नमस्ते दुनिया"


def test_txt_legacy_encoding_warns(tmp_path):
    p = tmp_path / "old.txt"
    p.write_bytes("café au lait".encode("cp1252"))
    r = txt_extractor.extract(p, LIMITS)
    assert r.units[0].text == "café au lait" and r.warnings


def test_txt_whitespace_only_is_empty_content(tmp_path):
    p = tmp_path / "blank.txt"
    p.write_text("  \n\n \t\n", encoding="utf-8")
    assert code_of(txt_extractor.extract, p, LIMITS) == ErrorCode.EMPTY_CONTENT


def test_txt_size_limit(tmp_path):
    p = tmp_path / "big.txt"
    p.write_text("x" * 100, encoding="utf-8")
    assert code_of(txt_extractor.extract, p, SafetyLimits(max_file_bytes=10)) == ErrorCode.FILE_TOO_LARGE


def test_txt_has_its_own_memory_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(txt_extractor, "MAX_TEXT_BYTES", 50)
    p = tmp_path / "t.txt"
    p.write_text("x" * 100, encoding="utf-8")
    assert code_of(txt_extractor.extract, p, LIMITS) == ErrorCode.FILE_TOO_LARGE


# ---- PDF -----------------------------------------------------------------------------------
def test_pdf_pages_become_units_with_page_locators(tmp_path):
    p = write_pdf(tmp_path / "a.pdf", ["Quarterly invoice total", "", "Printer toner order (urgent)"])
    r = pdf_extractor.extract(p, LIMITS)
    assert [u.locator.page_start for u in r.units] == [1, 3]
    assert "Quarterly invoice total" in r.units[0].text
    assert "Printer toner order (urgent)" in r.units[1].text
    assert r.metadata["pages"] == 3 and any("no extractable text" in w for w in r.warnings)


def test_pdf_without_text_layer_is_reported_as_needing_ocr(tmp_path):
    p = write_pdf(tmp_path / "scan.pdf", ["", ""])
    with pytest.raises(IngestionError, match="OCR") as info:
        pdf_extractor.extract(p, LIMITS)
    assert info.value.code == ErrorCode.EMPTY_CONTENT


def test_corrupt_pdf(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"%PDF-1.4\nthis is not really a pdf at all")
    assert code_of(pdf_extractor.extract, p, LIMITS) == ErrorCode.CORRUPT_FILE


def test_truncated_pdf(tmp_path):
    p = tmp_path / "cut.pdf"
    p.write_bytes(make_pdf(["hello world"])[:120])
    assert code_of(pdf_extractor.extract, p, LIMITS) in (ErrorCode.CORRUPT_FILE, ErrorCode.EMPTY_CONTENT)


def test_password_protected_pdf(tmp_path, monkeypatch):
    class Locked:
        is_encrypted = True
        pages = []

        def __init__(self, *a, **k):
            pass

        def decrypt(self, password):
            return 0  # pypdf: 0 = wrong password

    import pypdf
    monkeypatch.setattr(pypdf, "PdfReader", Locked)
    p = tmp_path / "locked.pdf"
    p.write_bytes(b"%PDF-1.4")
    assert code_of(pdf_extractor.extract, p, LIMITS) == ErrorCode.ENCRYPTED


def test_encrypted_pdf_with_missing_crypto_backend(tmp_path, monkeypatch):
    class NoCrypto:
        is_encrypted = True
        pages = []

        def __init__(self, *a, **k):
            pass

        def decrypt(self, password):
            raise ImportError("cryptography is required for AES")

    import pypdf
    monkeypatch.setattr(pypdf, "PdfReader", NoCrypto)
    p = tmp_path / "aes.pdf"
    p.write_bytes(b"%PDF-1.4")
    assert code_of(pdf_extractor.extract, p, LIMITS) == ErrorCode.ENCRYPTED


def test_pdf_page_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_extractor, "MAX_PAGES", 2)
    p = write_pdf(tmp_path / "long.pdf", ["a", "b", "c"])
    assert code_of(pdf_extractor.extract, p, LIMITS) == ErrorCode.LIMIT_EXCEEDED


# ---- DOCX ----------------------------------------------------------------------------------
def test_docx_paragraphs_headings_and_tables(tmp_path):
    from app.ingestion.extractors import docx_extractor
    p = write_docx(
        tmp_path / "a.docx",
        headings=[(1, "Pricing")],
        paragraphs=["The starter plan costs ten dollars.", "", "Annual billing saves two months."],
        table=[["Plan", "Price"], ["Starter", "10"]],
    )
    r = docx_extractor.extract(p, LIMITS)
    texts = [u.text for u in r.units]
    assert "Pricing" in texts[0] and "The starter plan costs ten dollars." in texts
    assert "Plan | Price\nStarter | 10" in texts
    para = next(u for u in r.units if u.text.startswith("Annual"))
    assert para.locator.section == "Pricing" and para.locator.para_start is not None
    numbers = [u.locator.para_start for u in r.units]
    assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)  # blank paragraph skipped


def test_docx_with_no_text(tmp_path):
    from app.ingestion.extractors import docx_extractor
    p = write_docx(tmp_path / "empty.docx", paragraphs=["", "  "])
    assert code_of(docx_extractor.extract, p, LIMITS) == ErrorCode.EMPTY_CONTENT


def test_corrupt_docx(tmp_path):
    from app.ingestion.extractors import docx_extractor
    p = tmp_path / "bad.docx"
    p.write_bytes(b"PK\x03\x04 definitely not a real docx")
    assert code_of(docx_extractor.extract, p, LIMITS) == ErrorCode.CORRUPT_FILE


def test_zip_without_word_parts_is_corrupt_docx(tmp_path):
    from app.ingestion.extractors import docx_extractor
    p = write_zip(tmp_path / "x.docx", {"hello.txt": b"hi"})
    assert code_of(docx_extractor.extract, p, LIMITS) == ErrorCode.CORRUPT_FILE


def test_docx_zip_bomb_is_blocked_before_parsing(tmp_path):
    from app.ingestion.extractors import docx_extractor
    p = write_zip(tmp_path / "bomb.docx", {"word/document.xml": b"<w/>", "word/media/zeros.bin": b"\x00" * (20 * 1024 * 1024)})
    assert code_of(docx_extractor.extract, p, LIMITS) == ErrorCode.ARCHIVE_BOMB
