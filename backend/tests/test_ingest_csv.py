import dataclasses

import pytest

from app.ingestion import tabular
from app.ingestion.extractors import ExtractionContext, csv_extractor
from app.ingestion.manifest import Manifest
from app.ingestion.models import ErrorCode, FileStatus, IngestionError, Locator
from app.ingestion.pipeline import ingest_paths
from app.ingestion.safety import SafetyLimits
from app.services.answering import answer_question
from app.services.index_store import load_index
from tests.conftest import fake_embed, fake_embed_query
from tests.ingest_helpers import write_csv

LIMITS = SafetyLimits()


def extract(settings, path):
    return csv_extractor.extract(path, LIMITS, ExtractionContext(settings=settings, sha256="0" * 64))


def code_of(settings, path):
    with pytest.raises(IngestionError) as info:
        extract(settings, path)
    return info.value.code


def texts(result):
    return [t for t, _ in result.chunks]


# ---- shared helpers --------------------------------------------------------------------------
def test_cell_text_normalises_values():
    import datetime as dt

    assert tabular.cell_text(None) == "" and tabular.cell_text(True) == "TRUE"
    assert tabular.cell_text(3.0) == "3" and tabular.cell_text(2.5) == "2.5" and tabular.cell_text(7) == "7"
    assert tabular.cell_text(0.1 + 0.2) == "0.3"
    assert tabular.cell_text(dt.datetime(2024, 1, 2)) == "2024-01-02"
    assert tabular.cell_text(dt.datetime(2024, 1, 2, 13, 5)) == "2024-01-02 13:05:00"
    assert tabular.cell_text("  a \n b\x07 ") == "a b"


def test_header_detection():
    assert tabular.looks_like_header(["Name", "Qty"], [["x", "2"]])
    assert not tabular.looks_like_header(["1", "2"], [["3", "4"]])  # numbers: this is data
    assert tabular.looks_like_header(["Amount", "Amount"], [["1", "2"]])  # duplicate names are still a header
    assert not tabular.looks_like_header(["", "", "x"], [])  # mostly empty
    assert not tabular.looks_like_header(["", ""], [])


def test_unique_headers_fill_blanks_and_dedupe():
    assert tabular.unique_headers(["A", "", "a", "B"], 5) == ["A", "Column 2", "a (2)", "B", "Column 5"]


def test_chunk_rows_repeat_header_and_track_row_ranges():
    rows = [(n, [f"v{n}", f"w{n}"]) for n in range(2, 8)]
    chunks = tabular.chunk_rows(rows, ["Col1", "Col2"], target_chars=110, sheet="S")
    assert len(chunks) > 1
    for text, loc in chunks:
        assert text.startswith("Sheet: S\nColumns: Col1 | Col2\nRow ")
        assert loc.sheet == "S"
    spans = [(loc.row_start, loc.row_end) for _, loc in chunks]
    assert spans[0][0] == 2 and spans[-1][1] == 7
    assert all(b[0] == a[1] + 1 for a, b in zip(spans, spans[1:]))  # contiguous, no row twice, none lost


def test_chunk_rows_oversized_row_is_split_but_keeps_its_row_number():
    chunks = tabular.chunk_rows([(5, ["word " * 400])], ["Notes"], target_chars=300)
    assert len(chunks) > 1 and all(loc.row_start == loc.row_end == 5 for _, loc in chunks)
    assert all(t.startswith("Columns: Notes\n") for t, _ in chunks)


# ---- delimiter and encoding -------------------------------------------------------------------
@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiters_are_detected(settings, tmp_path, delimiter):
    p = write_csv(tmp_path / "d.csv", "\n".join(delimiter.join(r) for r in [["name", "city"], ["Ana", "Pune"], ["Bo", "Delhi"]]))
    r = extract(settings, p)
    assert r.metadata["delimiter"] == delimiter and r.metadata["columns"] == 2
    assert "Row 2: name: Ana; city: Pune" in texts(r)[0]


def test_tsv_extension_prefers_tab_and_comma_in_quotes_is_data(settings, tmp_path):
    p = write_csv(tmp_path / "d.tsv", 'name\tnote\nAna\t"likes a, b, c"\n')
    r = extract(settings, p)
    assert r.metadata["delimiter"] == "\t" and "note: likes a, b, c" in texts(r)[0]


def test_semicolon_csv_with_decimal_commas(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "d.csv", "item;price\nTea;1,5\nCoffee;2,25\n"))
    assert r.metadata["delimiter"] == ";" and "price: 2,25" in texts(r)[0]


def test_single_column_file(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "d.csv", "fruit\napple\npear\n"))
    assert r.metadata["columns"] == 1 and "Row 3: fruit: pear" in texts(r)[0]


@pytest.mark.parametrize(
    "encoding, expect_warning",
    [("utf-8", False), ("utf-8-sig", False), ("utf-16", False), ("cp1252", True)],
)
def test_encodings(settings, tmp_path, encoding, expect_warning):
    p = write_csv(tmp_path / "e.csv", "name,city\nJosé,Zürich\n", encoding=encoding)
    r = extract(settings, p)
    assert "name: José; city: Zürich" in texts(r)[0]
    assert bool(r.warnings) == expect_warning
    assert not any("\ufeff" in t for t in texts(r))  # BOM must not leak into the first header


def test_non_latin_text(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "h.csv", "नाम,शहर\nअनु,पुणे\n"))
    assert "नाम: अनु; शहर: पुणे" in texts(r)[0]


# ---- headers and row numbers ---------------------------------------------------------------------
def test_headers_and_row_numbers_are_preserved(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "s.csv", "id,name\n1,Ana\n2,Bo\n3,Cy\n"))
    (text, loc), = r.chunks
    assert text.splitlines()[0] == "Columns: id | name"
    assert (loc.row_start, loc.row_end, loc.label) == (2, 4, "rows 2–4") and loc.sheet is None
    assert r.metadata["header"] is True and r.metadata["rows"] == 3


def test_file_without_header_gets_generic_column_names(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "n.csv", "1,2.5\n3,4.5\n"))
    (text, loc), = r.chunks
    assert "Columns:" not in text and "Row 1: Column 1: 1; Column 2: 2.5" in text
    assert loc.label == "rows 1–2" and r.metadata["header"] is False


def test_blank_rows_keep_their_numbers_and_multiline_cells_count_as_one_row(settings, tmp_path):
    p = write_csv(tmp_path / "m.csv", 'id,note\n1,first\n\n2,"line one\nline two"\n3,last\n')
    (text, loc), = extract(settings, p).chunks
    assert "Row 2: id: 1; note: first" in text
    assert "Row 4: id: 2; note: line one line two" in text  # blank row 3 still counts; cell flattened
    assert "Row 5: id: 3; note: last" in text and loc.label == "rows 2–5"


def test_empty_cells_are_left_out_of_the_row_text(settings, tmp_path):
    (text, _), = extract(settings, write_csv(tmp_path / "e.csv", "a,b,c\n1,,3\n")).chunks
    assert "Row 2: a: 1; c: 3" in text and "b:" not in text.split("Row 2:")[1]


def test_duplicate_and_blank_headers_are_made_unique(settings, tmp_path):
    (text, _), = extract(settings, write_csv(tmp_path / "d.csv", "x,,x\n1,2,3\n")).chunks
    assert text.splitlines()[0] == "Columns: x | Column 2 | x (2)"


def test_many_rows_become_several_header_carrying_chunks(settings, tmp_path):
    body = "".join(f"{i},name{i},some descriptive text {i}\n" for i in range(1, 201))
    s = dataclasses.replace(settings, chunk_target_chars=500)
    r = extract(s, write_csv(tmp_path / "big.csv", "id,name,desc\n" + body))
    assert len(r.chunks) > 5
    assert all(t.startswith("Columns: id | name | desc\nRow ") for t in texts(r))
    spans = [(l.row_start, l.row_end) for _, l in r.chunks]
    assert spans[0][0] == 2 and spans[-1][1] == 201 and all(b[0] == a[1] + 1 for a, b in zip(spans, spans[1:]))
    assert all(len(t) <= 500 for t in texts(r))


def test_huge_single_cell_is_split_not_rejected(settings, tmp_path):
    p = write_csv(tmp_path / "h.csv", "id,notes\n1," + "lorem ipsum " * 30000 + "\n")  # 360 KB cell > csv default limit
    r = extract(settings, p)
    assert len(r.chunks) > 100 and all(l.row_start == l.row_end == 2 for _, l in r.chunks)
    import csv
    assert csv.field_size_limit() == 131072  # the global limit was restored


# ---- malformed, ragged and empty ------------------------------------------------------------------
def test_ragged_rows_warn_and_extra_cells_get_generic_names(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "r.csv", "a,b\n1,2,3\n4\n5,6\n"))
    assert any("2 row(s) have a different number of columns" in w for w in r.warnings)
    text = texts(r)[0]
    assert "Row 2: a: 1; b: 2; Column 3: 3" in text and "Row 3: a: 4" in text


def test_unterminated_quote_is_parsed_leniently_with_warning(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "q.csv", 'a,b\n1,"never closed\n2,3\n'))
    assert any("malformed quoting" in w for w in r.warnings)
    assert "never closed" in texts(r)[0]


def test_stray_quote_in_the_middle_of_a_field(settings, tmp_path):
    r = extract(settings, write_csv(tmp_path / "q.csv", 'a,b\n"x"y,2\n3,4\n'))
    assert r.chunks and "Row 3: a: 3; b: 4" in texts(r)[0]


def test_nul_bytes_are_removed(settings, tmp_path):
    p = tmp_path / "z.csv"
    p.write_bytes(b"a,b\n1,tw\x00o\n")
    assert "b: two" in texts(extract(settings, p))[0]


@pytest.mark.parametrize("content", ["", "\n\n\n", "   \n  \n", ",,\n,,\n", "\ufeff\n"])
def test_empty_or_blank_csv_is_empty_content(settings, tmp_path, content):
    assert code_of(settings, write_csv(tmp_path / "e.csv", content)) == ErrorCode.EMPTY_CONTENT


def test_header_only_csv_is_empty_content_with_a_clear_message(settings, tmp_path):
    p = write_csv(tmp_path / "h.csv", "id,name\n")
    with pytest.raises(IngestionError, match="header row but no data rows"):
        extract(settings, p)


def test_row_limit(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(tabular, "MAX_TABLE_ROWS", 3)
    assert code_of(settings, write_csv(tmp_path / "l.csv", "a\n1\n2\n3\n4\n")) == ErrorCode.LIMIT_EXCEEDED


def test_size_limit(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(csv_extractor, "MAX_TEXT_BYTES", 10)
    assert code_of(settings, write_csv(tmp_path / "l.csv", "a,b\n" + "1,2\n" * 10)) == ErrorCode.FILE_TOO_LARGE


# ---- through the pipeline -------------------------------------------------------------------------
def ask(settings, question, answer="ok [1]."):
    s = dataclasses.replace(settings, min_score=0.2)
    return answer_question(question, load_index(s.index_path), s, fake_embed_query, lambda p, st: answer)


def test_csv_end_to_end_with_row_citation(settings, tmp_path):
    p = write_csv(tmp_path / "sales.csv", "region,product,amount\nWest,Widget,120\nEast,Gadget,90\n")
    report = ingest_paths([p], settings, fake_embed)
    assert [o.status for o in report.outcomes] == [FileStatus.INDEXED]
    node, = list(Manifest.load(settings.manifest_file))
    assert node.source_type == "csv" and node.chunk_count == 1
    r = ask(settings, "gadget amount east")
    assert (r.sources[0].title, r.sources[0].location_label) == ("sales.csv", "rows 2–3")
    assert r.sources[0].source_type == "csv"
    rec = load_index(settings.index_path).records[0]
    assert rec["locator"] == {"row_start": 2, "row_end": 3} and rec["start"] == rec["end"] == 0.0


def test_csv_warnings_reach_the_manifest_and_failures_are_graceful(settings, tmp_path):
    cp = write_csv(tmp_path / "old.csv", "name,city\nJosé,Zürich\n", encoding="cp1252")
    empty = write_csv(tmp_path / "empty.csv", "\n\n")
    report = ingest_paths([cp, empty], settings, fake_embed)
    assert [o.status for o in report.outcomes] == [FileStatus.INDEXED, FileStatus.FAILED]
    assert report.outcomes[1].error_code == ErrorCode.EMPTY_CONTENT
    assert any("cp1252" in w for w in report.outcomes[0].warnings)


def test_csv_renamed_to_txt_is_still_indexed_as_plain_text(settings, tmp_path):
    p = write_csv(tmp_path / "data.txt", "a,b\n1,2\n")
    ingest_paths([p], settings, fake_embed)
    assert load_index(settings.index_path).records[0]["source_type"] == "txt"


def test_locator_roundtrip_for_csv_rows():
    assert Locator.from_dict(Locator(row_start=2, row_end=9).to_dict()) == Locator(row_start=2, row_end=9)
