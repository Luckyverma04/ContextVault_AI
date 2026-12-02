import dataclasses
import datetime as dt
import time
import types

import pytest

from app.ingestion import tabular
from app.ingestion.extractors import ExtractionContext, xlsx_extractor
from app.ingestion.manifest import Manifest
from app.ingestion.models import ErrorCode, FileStatus, IngestionError
from app.ingestion.pipeline import ingest_paths
from app.ingestion.safety import SafetyLimits
from app.services.answering import answer_question
from app.services.index_store import load_index
from tests.conftest import fake_embed, fake_embed_query
from tests.ingest_helpers import add_cached_formula_values, write_xlsx, write_zip

LIMITS = SafetyLimits()


def extract(settings, path, limits=LIMITS):
    return xlsx_extractor.extract(path, limits, ExtractionContext(settings=settings, sha256="0" * 64))


def code_of(settings, path):
    with pytest.raises(IngestionError) as info:
        extract(settings, path)
    return info.value.code


def labels(result):
    return [loc.label for _, loc in result.chunks]


def test_multiple_sheets_keep_names_headers_and_row_ranges(settings, tmp_path):
    p = write_xlsx(tmp_path / "workbook.xlsx", {
        "Sales": [["Region", "Amount"], ["West", 120], ["East", 90], ["North", 60]],
        "Staff": [["Name", "Team"], ["Ana", "Ops"], ["Bo", "Dev"]],
    })
    r = extract(settings, p)
    assert labels(r) == ["Sales · rows 2–4", "Staff · rows 2–3"]
    sales, staff = r.chunks[0][0], r.chunks[1][0]
    assert sales.startswith("Sheet: Sales\nColumns: Region | Amount\n")
    assert "Row 3: Region: East; Amount: 90" in sales
    assert "Row 3: Name: Bo; Team: Dev" in staff
    assert r.metadata == {"sheets": 2, "rows": 5}


def test_citation_format_matches_the_spec(settings, tmp_path):
    rows = [["id", "v"]] + [[i, f"val{i}"] for i in range(1, 15)]
    p = write_xlsx(tmp_path / "workbook.xlsx", {"Sheet1": rows})
    (_, loc), = extract(settings, p).chunks
    assert f"workbook.xlsx · {loc.label}" == "workbook.xlsx · Sheet1 · rows 2–15"


def test_header_not_on_the_first_row_and_gaps_keep_real_row_numbers(settings, tmp_path):
    p = write_xlsx(tmp_path / "g.xlsx", {"S": {"A3": "Name", "B3": "Qty", "A4": "x", "B4": 2, "A7": "y", "B7": 3}})
    r = extract(settings, p)
    (text, loc), = r.chunks
    assert (loc.row_start, loc.row_end) == (4, 7)
    assert "Row 4: Name: x; Qty: 2" in text and "Row 7: Name: y; Qty: 3" in text and "Row 5" not in text


def test_many_rows_split_into_chunks_that_each_name_the_sheet_and_columns(settings, tmp_path):
    rows = [["id", "text"]] + [[i, f"description number {i}"] for i in range(1, 301)]
    p = write_xlsx(tmp_path / "big.xlsx", {"Data": rows})
    r = extract(dataclasses.replace(settings, chunk_target_chars=600), p)
    assert len(r.chunks) > 5
    assert all(t.startswith("Sheet: Data\nColumns: id | text\n") for t, _ in r.chunks)
    spans = [(l.row_start, l.row_end) for _, l in r.chunks]
    assert spans[0][0] == 2 and spans[-1][1] == 301 and all(b[0] == a[1] + 1 for a, b in zip(spans, spans[1:]))


def test_value_types_are_rendered_readably(settings, tmp_path):
    p = write_xlsx(tmp_path / "t.xlsx", {"S": [
        ["when", "flag", "ratio", "count", "stamp"],
        [dt.datetime(2024, 3, 5), True, 0.25, 3.0, dt.datetime(2024, 3, 5, 14, 30)],
    ]})
    text = extract(settings, p).chunks[0][0]
    assert "when: 2024-03-05; flag: TRUE; ratio: 0.25; count: 3; stamp: 2024-03-05 14:30:00" in text


# ---- empty and special sheets -----------------------------------------------------------------------
def test_empty_and_header_only_sheets_are_skipped_with_warnings(settings, tmp_path):
    p = write_xlsx(tmp_path / "e.xlsx", {
        "Empty": [],
        "HeaderOnly": [["a", "b"]],
        "Real": [["a", "b"], [1, 2]],
    })
    r = extract(settings, p)
    assert labels(r) == ["Real · row 2"]
    assert any("'Empty' is empty" in w for w in r.warnings)
    assert any("'HeaderOnly' has a header row but no data rows" in w for w in r.warnings)


def test_workbook_with_no_data_at_all_is_empty_content(settings, tmp_path):
    assert code_of(settings, write_xlsx(tmp_path / "e.xlsx", {"A": [], "B": [[None, None]]})) == ErrorCode.EMPTY_CONTENT


def test_hidden_sheets_are_indexed_but_flagged(settings, tmp_path):
    p = write_xlsx(tmp_path / "h.xlsx", {"Vis": [["a"], [1]], "Secret": [["b"], [2]]}, hidden={"Secret"})
    r = extract(settings, p)
    assert labels(r) == ["Vis · row 2", "Secret · row 2"]
    assert any("'Secret' is hidden" in w for w in r.warnings)


def test_chart_sheets_are_skipped(settings, tmp_path, monkeypatch):
    import openpyxl

    real = openpyxl.load_workbook(str(write_xlsx(tmp_path / "c.xlsx", {"Data": [["a"], [1]]})), read_only=True, data_only=True)

    class Fake:
        sheetnames = ["Chart1", "Data"]

        def __getitem__(self, name):
            return types.SimpleNamespace(title=name) if name == "Chart1" else real["Data"]

        def close(self):
            real.close()

    monkeypatch.setattr(openpyxl, "load_workbook", lambda *a, **k: Fake())
    r = extract(settings, tmp_path / "c.xlsx")
    assert labels(r) == ["Data · row 2"] and any("'Chart1' is a chart sheet" in w for w in r.warnings)


def test_huge_declared_dimension_does_not_explode(settings, tmp_path):
    p = write_xlsx(tmp_path / "d.xlsx", {"S": {"A1": "h", "A2": "v", "ZZ3000": "far away"}})
    started = time.time()
    r = extract(settings, p)
    assert time.time() - started < 10
    assert "Row 3000: Column 702: far away" in r.chunks[0][0] and r.chunks[0][1].row_end == 3000


# ---- formulas ----------------------------------------------------------------------------------------
def test_formula_cells_use_their_calculated_value(settings, tmp_path):
    p = write_xlsx(tmp_path / "f.xlsx", {"S": [["item", "price"], ["a", 10], ["b", 20], ["total", "=SUM(B2:B3)"]]})
    add_cached_formula_values(p, "xl/worksheets/sheet1.xml", ["30"])
    r = extract(settings, p)
    assert "Row 4: item: total; price: 30" in r.chunks[0][0] and "=SUM" not in r.chunks[0][0]
    assert not r.warnings


def test_formulas_that_were_never_calculated_are_indexed_as_text_with_a_warning(settings, tmp_path):
    p = write_xlsx(tmp_path / "f.xlsx", {"S": [["item", "price"], ["a", 10], ["total", "=SUM(B2:B2)"]]})
    r = extract(settings, p)
    assert "Row 3: item: total; price: =SUM(B2:B2)" in r.chunks[0][0]
    assert any("1 formula cell(s) have no calculated value" in w for w in r.warnings)


def test_formula_pass_failure_still_returns_values(settings, tmp_path, monkeypatch):
    import openpyxl

    p = write_xlsx(tmp_path / "f.xlsx", {"S": [["a", "b"], [1, 2]]})
    real, calls = openpyxl.load_workbook, []

    def flaky(path, **kw):
        calls.append(kw.get("data_only"))
        if kw.get("data_only") is False:
            raise RuntimeError("boom")
        return real(path, **kw)

    monkeypatch.setattr(openpyxl, "load_workbook", flaky)
    assert "Row 2: a: 1; b: 2" in extract(settings, p).chunks[0][0] and calls == [True, False]


# ---- corrupt, hostile, limits -----------------------------------------------------------------------------
def test_corrupt_xlsx(settings, tmp_path):
    p = write_zip(tmp_path / "bad.xlsx", {"xl/workbook.xml": b"<<not xml", "[Content_Types].xml": b"x"})
    assert code_of(settings, p) == ErrorCode.CORRUPT_FILE


def test_zip_without_workbook_parts_is_corrupt_xlsx(settings, tmp_path):
    assert code_of(settings, write_zip(tmp_path / "z.xlsx", {"hello.txt": b"hi"})) == ErrorCode.CORRUPT_FILE


def test_truncated_xlsx(settings, tmp_path):
    good = write_xlsx(tmp_path / "g.xlsx", {"S": [["a"], [1]]}).read_bytes()
    bad = tmp_path / "t.xlsx"
    bad.write_bytes(good[: len(good) // 2])
    assert code_of(settings, bad) == ErrorCode.CORRUPT_FILE


def test_xlsx_zip_bomb_is_blocked_before_parsing(settings, tmp_path):
    p = write_zip(tmp_path / "bomb.xlsx", {"xl/workbook.xml": b"<workbook/>", "xl/big.bin": b"\0" * (5 * 1024**2)})
    assert code_of(settings, p) == ErrorCode.ARCHIVE_BOMB


def test_row_limit(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(tabular, "MAX_TABLE_ROWS", 5)
    p = write_xlsx(tmp_path / "r.xlsx", {"A": [["h"]] + [[i] for i in range(4)], "B": [["h"]] + [[i] for i in range(4)]})
    assert code_of(settings, p) == ErrorCode.LIMIT_EXCEEDED  # the limit applies to the whole workbook


def test_sheet_limit(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(xlsx_extractor, "MAX_SHEETS", 2)
    p = write_xlsx(tmp_path / "s.xlsx", {n: [["h"], [1]] for n in "ABC"})
    assert code_of(settings, p) == ErrorCode.LIMIT_EXCEEDED


# ---- through the pipeline -------------------------------------------------------------------------------------
def ask(settings, question, answer="ok [1]."):
    s = dataclasses.replace(settings, min_score=0.2)
    return answer_question(question, load_index(s.index_path), s, fake_embed_query, lambda p, st: answer)


def test_xlsx_end_to_end_with_sheet_and_row_citation(settings, tmp_path):
    p = write_xlsx(tmp_path / "workbook.xlsx", {
        "Sales": [["region", "amount"], ["West", 120], ["East", 90]],
        "Staff": [["name", "team"], ["Ana", "Ops"]],
    })
    report = ingest_paths([p], settings, fake_embed)
    assert report.outcomes[0].status == FileStatus.INDEXED and report.outcomes[0].chunks == 2
    assert list(Manifest.load(settings.manifest_file))[0].source_type == "xlsx"
    r = ask(settings, "east amount sales")
    assert (r.sources[0].title, r.sources[0].location_label) == ("workbook.xlsx", "Sales · rows 2–3")
    r = ask(settings, "ana team ops staff")
    assert r.sources[0].location_label == "Staff · row 2"
    rec = [x for x in load_index(settings.index_path).records if x["locator"]["sheet"] == "Staff"][0]
    assert rec["locator"] == {"sheet": "Staff", "row_start": 2, "row_end": 2} and rec["source_type"] == "xlsx"


def test_xlsx_with_wrong_extension_is_detected_by_content(settings, tmp_path):
    p = write_xlsx(tmp_path / "data.csv", {"S": [["a", "b"], [1, 2]]})
    report = ingest_paths([p], settings, fake_embed)
    assert report.outcomes[0].status == FileStatus.INDEXED
    assert any("does not match the content; treated as xlsx" in w for w in report.outcomes[0].warnings)


def test_empty_workbook_fails_gracefully_and_does_not_stop_the_batch(settings, tmp_path):
    bad = write_xlsx(tmp_path / "empty.xlsx", {"A": []})
    good = write_xlsx(tmp_path / "good.xlsx", {"A": [["a"], [1]]})
    report = ingest_paths([bad, good], settings, fake_embed)
    assert [o.status for o in report.outcomes] == [FileStatus.FAILED, FileStatus.INDEXED]
    assert report.outcomes[0].error_code == ErrorCode.EMPTY_CONTENT


def test_legacy_xls_gets_a_helpful_message(settings, tmp_path):
    p = tmp_path / "old.xls"
    p.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100)
    o = ingest_paths([p], settings, fake_embed).outcomes[0]
    assert o.status == FileStatus.SKIPPED and "re-save it as .docx/.xlsx" in o.message
