from app.ingestion.models import Chunk, ErrorCode, FileNode, FileStatus, Locator


def test_locator_labels():
    assert Locator(page_start=3, page_end=3).label == "p. 3"
    assert Locator(page_start=3).label == "p. 3"
    assert Locator(page_start=3, page_end=5).label == "pp. 3-5"
    assert Locator(para_start=4, para_end=4).label == "¶ 4"
    assert Locator(line_start=1, line_end=9).label == "lines 1-9"
    assert Locator(para_start=2, para_end=3, section="Intro").label == "¶ 2-3, § Intro"
    assert Locator().label == ""


def test_locator_roundtrip_drops_none_and_ignores_unknown_keys():
    loc = Locator(page_start=2, page_end=4)
    assert loc.to_dict() == {"page_start": 2, "page_end": 4}
    assert Locator.from_dict(loc.to_dict()) == loc
    assert Locator.from_dict({"page_start": 1, "future_field": "x"}) == Locator(page_start=1)
    assert Locator.from_dict(None) == Locator()


def test_locator_merge_spans_both():
    merged = Locator(page_start=2, page_end=2).merge(Locator(page_start=3, page_end=4))
    assert (merged.page_start, merged.page_end) == (2, 4)
    merged = Locator(para_start=5, para_end=5, section="A").merge(Locator(para_start=7, para_end=7))
    assert (merged.para_start, merged.para_end, merged.section) == (5, 7, "A")


def test_chunk_record_keeps_every_legacy_key():
    chunk = Chunk("f1", "r1", "pdf", "report.pdf", "hello", Locator(page_start=1, page_end=1), ordinal=3)
    rec = chunk.to_record(chunk_id=7)
    for key in ("chunk_id", "title", "number", "start", "end", "text"):
        assert key in rec  # needed by retrieval/answering built for the video-only index
    assert rec["chunk_id"] == 7 and rec["title"] == "report.pdf" and rec["text"] == "hello"
    assert rec["file_id"] == "f1" and rec["root_file_id"] == "r1" and rec["source_type"] == "pdf"
    assert rec["chunk_key"] == "f1:3" and rec["locator"] == {"page_start": 1, "page_end": 1}


def test_file_node_roundtrip():
    node = FileNode(
        file_id="a", root_file_id="a", name="x.txt", source_path="/tmp/x.txt", source_type="txt",
        size_bytes=3, sha256="ab" * 32, status=FileStatus.FAILED, error_code=ErrorCode.CORRUPT_FILE,
        error_message="bad", warnings=["w"],
    )
    data = node.to_dict()
    assert data["status"] == "failed" and data["error_code"] == "corrupt_file"
    again = FileNode.from_dict({**data, "unknown_future_key": 1})
    assert again == node


# ---- Phase 2B: sheets, rows and timestamps -------------------------------------------------------------
def test_spreadsheet_locator_labels():
    assert Locator(row_start=2, row_end=15).label == "rows 2–15"
    assert Locator(row_start=7, row_end=7).label == "row 7"
    assert Locator(sheet="Sheet1", row_start=2, row_end=15).label == "Sheet1 · rows 2–15"
    assert Locator(sheet="Notes").label == "Notes"


def test_timestamp_locator_labels():
    assert Locator(time_start=5, time_end=10).label == "00:05 - 00:10"
    assert Locator(time_start=3725.4, time_end=3800).label == "1:02:05 - 1:03:20"
    assert Locator(time_start=7).label == "00:07 - 00:07"


def test_new_locator_fields_merge_and_roundtrip():
    merged = Locator(sheet="S", row_start=2, row_end=5).merge(Locator(sheet="S", row_start=6, row_end=9))
    assert (merged.sheet, merged.row_start, merged.row_end) == ("S", 2, 9)
    t = Locator(time_start=1.5, time_end=4.0).merge(Locator(time_start=3.0, time_end=9.5))
    assert (t.time_start, t.time_end) == (1.5, 9.5)
    loc = Locator(sheet="S", row_start=2, row_end=9, time_start=1.0, time_end=2.0)
    assert Locator.from_dict(loc.to_dict()) == loc
    assert Locator.from_dict({"page_start": 1, "future_field": "ignored"}) == Locator(page_start=1)


def test_old_locators_are_unchanged_by_the_new_fields():
    assert Locator(page_start=1, page_end=2).to_dict() == {"page_start": 1, "page_end": 2}


def test_record_kind_and_timed_chunk_records():
    from app.ingestion.models import record_kind

    assert [record_kind(t) for t in ("wav", "mp3", "mp4", "mov", "mkv", "webm", "pdf", "csv", "xlsx")] == [
        "audio", "audio", "video", "video", "video", "video", "pdf", "csv", "xlsx"]
    rec = Chunk("f", "f", "audio", "a.wav", "hi", Locator(time_start=5.0, time_end=9.5), 0).to_record(0)
    assert (rec["start"], rec["end"]) == (5.0, 9.5) and rec["locator"] == {"time_start": 5.0, "time_end": 9.5}
    plain = Chunk("f", "f", "pdf", "a.pdf", "hi", Locator(page_start=1), 0).to_record(0)
    assert (plain["start"], plain["end"]) == (0.0, 0.0)
