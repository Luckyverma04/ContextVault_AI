import pytest

from app.ingestion.detect import detect_type
from tests.ingest_helpers import make_pdf, write_docx, write_zip


def put(tmp_path, name, data: bytes):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def test_pdf_docx_and_ooxml_types(tmp_path):
    assert detect_type(put(tmp_path, "a.pdf", make_pdf(["hi"]))) == "pdf"
    assert detect_type(write_docx(tmp_path / "a.docx", paragraphs=["hi"])) == "docx"
    assert detect_type(write_zip(tmp_path / "a.xlsx", {"xl/workbook.xml": b"<x/>"})) == "xlsx"
    assert detect_type(write_zip(tmp_path / "a.pptx", {"ppt/presentation.xml": b"<x/>"})) == "pptx"
    assert detect_type(write_zip(tmp_path / "a.zip", {"readme.txt": b"hi"})) == "zip"


def test_content_beats_extension(tmp_path):
    assert detect_type(put(tmp_path, "renamed.txt", make_pdf(["hi"]))) == "pdf"
    assert detect_type(put(tmp_path, "fake.pdf", b"just some text\n")) == "txt"
    assert detect_type(write_docx(tmp_path / "x.zip", paragraphs=["hi"])) == "docx"


@pytest.mark.parametrize("name,data,expected", [
    ("a.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20, "png"),
    ("a.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 20, "jpeg"),
    ("a.mp3", b"ID3\x04\x00" + b"\x00" * 20, "mp3"),
    ("a.wav", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20, "wav"),
    ("a.mp4", b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20, "mp4"),
    ("a.mov", b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 20, "mov"),
    ("a.mkv", b"\x1a\x45\xdf\xa3\x93\x42\x82\x88matroska" + b"\x00" * 20, "mkv"),
    ("a.webm", b"\x1a\x45\xdf\xa3\x93\x42\x82\x88webm" + b"\x00" * 20, "webm"),
    ("b.mp3", b"\xff\xfb\x90\x00" + b"\x00" * 20, "mp3"),
    ("c.mp3", b"\xff\xe3\x18\xc4" + b"\x00" * 20, "mp3"),
    ("a.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 20, "ole"),
    ("a.gz", b"\x1f\x8b\x08" + b"\x00" * 20, "gzip"),
])
def test_binary_signatures(tmp_path, name, data, expected):
    assert detect_type(put(tmp_path, name, data)) == expected


def test_text_variants(tmp_path):
    assert detect_type(put(tmp_path, "a.txt", "hello wörld\n".encode("utf-8"))) == "txt"
    assert detect_type(put(tmp_path, "b.txt", "hello".encode("utf-16"))) == "txt"
    assert detect_type(put(tmp_path, "c.txt", "café".encode("cp1252"))) == "txt"
    assert detect_type(put(tmp_path, "d.txt", ("नमस्ते " * 3000).encode("utf-8"))) == "txt"  # cut mid-character


def test_csv_is_detected_but_separate_from_txt(tmp_path):
    assert detect_type(put(tmp_path, "a.csv", b"a,b\n1,2\n")) == "csv"


def test_unknown_and_empty(tmp_path):
    assert detect_type(put(tmp_path, "x.bin", bytes(range(256)) * 4)) == "unknown"
    assert detect_type(put(tmp_path, "e.txt", b"")) == "empty"


def test_truncated_zip_is_still_a_zip_type(tmp_path):
    assert detect_type(put(tmp_path, "t.docx", b"PK\x03\x04garbage")) == "zip"


def test_content_beats_extension_for_media_and_spreadsheets(tmp_path):
    assert detect_type(put(tmp_path, "song.txt", b"ID3\x04\x00" + b"\x00" * 20)) == "mp3"
    assert detect_type(put(tmp_path, "data.csv", b"\x00\x00\x00\x18ftypisom" + b"\x00" * 20)) == "mp4"
    assert detect_type(put(tmp_path, "t.tsv", b"a\tb\n1\t2\n")) == "csv"
