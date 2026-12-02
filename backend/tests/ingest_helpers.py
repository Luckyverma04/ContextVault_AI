"""Builders for test files (no external tools needed)."""
import zipfile
from pathlib import Path


def make_pdf(pages: list[str]) -> bytes:
    """A valid minimal PDF with one Helvetica text line per page ('' = blank page)."""
    objects: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_id = 3 + 2 * n
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1") if text else b""
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def write_pdf(path: Path, pages: list[str]) -> Path:
    path.write_bytes(make_pdf(pages))
    return path


def write_docx(path: Path, paragraphs=(), headings=(), table=None) -> Path:
    import docx

    document = docx.Document()
    for level, text in headings:
        document.add_heading(text, level=level)
    for text in paragraphs:
        document.add_paragraph(text)
    if table:
        t = document.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                t.cell(r, c).text = value
    document.save(str(path))
    return path


def write_zip(path: Path, members: dict[str, bytes], compression=zipfile.ZIP_DEFLATED) -> Path:
    with zipfile.ZipFile(path, "w", compression) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


# ---- Phase 2B: spreadsheets and media --------------------------------------------------------
def write_csv(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_bytes(text.encode(encoding))
    return path


def write_xlsx(path: Path, sheets: dict, hidden=()) -> Path:
    """`sheets` maps sheet name -> list of rows, or -> {"A3": value, ...} for exact cell placement."""
    import openpyxl

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, content in sheets.items():
        ws = wb.create_sheet(name)
        if isinstance(content, dict):
            for ref, value in content.items():
                ws[ref] = value
        else:
            for row in content:
                ws.append(row)
        if name in hidden:
            ws.sheet_state = "hidden"
    wb.save(str(path))
    return path


def add_cached_formula_values(path: Path, sheet_xml: str, values: list[str]) -> Path:
    """openpyxl writes formulas without a calculated value (`<f>..</f><v></v>`), like a workbook that
    was never opened in Excel. This fills the `<v>` of each formula, in order, to mimic one that was."""
    import re

    with zipfile.ZipFile(path) as z:
        members = {n: z.read(n) for n in z.namelist()}
    it = iter(values)
    members[sheet_xml] = re.sub(
        rb"(<f>[^<]*</f>)<v></v>", lambda m: m.group(1) + b"<v>" + next(it).encode() + b"</v>", members[sheet_xml]
    )
    return write_zip(path, members)


def write_wav(path: Path, seconds: float = 1.0, frequency: int = 440) -> Path:
    """A real, valid mono 16-bit WAV (a sine tone)."""
    import math
    import struct
    import wave

    rate = 8000
    frames = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * frequency * i / rate))) for i in range(int(rate * seconds))
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return path


def write_fake_mp3(path: Path, salt: str = "") -> Path:
    """Bytes that are detected as MP3 (ID3 header); `salt` makes the content (and SHA-256) unique."""
    path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 64 + salt.encode())
    return path


def write_fake_mp4(path: Path, salt: str = "") -> Path:
    path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x01" * 200 + salt.encode())
    return path
