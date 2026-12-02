import dataclasses

import pytest

from app.ingestion.manifest import Manifest
from app.ingestion.models import ErrorCode, FileStatus
from app.ingestion.pipeline import ingest_paths
from app.services.answering import answer_question
from app.services.index_store import load_index
from tests.conftest import fake_embed, fake_embed_query
from tests.ingest_helpers import write_docx, write_pdf


def run(settings, *paths, embed=fake_embed):
    return ingest_paths([*paths], settings, embed)


def ask(settings, question, answer="ok [1]."):
    s = dataclasses.replace(settings, min_score=0.2)
    return answer_question(question, load_index(s.index_path), s, fake_embed_query, lambda p, st: answer)


def test_ingest_txt_pdf_docx_end_to_end(tmp_path, settings):
    txt = tmp_path / "notes.txt"
    txt.write_text("The warehouse closes at nine in the evening.\n\nForklift training is mandatory.", encoding="utf-8")
    pdf = write_pdf(tmp_path / "invoice.pdf", ["Quarterly invoice total increased", "Printer toner order"])
    doc = write_docx(tmp_path / "policy.docx", headings=[(1, "Leave")], paragraphs=["Employees receive twenty vacation days."])
    report = run(settings, txt, pdf, doc)

    assert [o.status for o in report.outcomes] == [FileStatus.INDEXED] * 3 and not report.has_failures
    assert report.total_chunks == len(load_index(settings.index_path))

    r = ask(settings, "quarterly invoice total")
    assert (r.sources[0].title, r.sources[0].location_label) == ("invoice.pdf", "pp. 1-2")  # both short pages fit one chunk
    r = ask(settings, "vacation days employees")
    assert r.sources[0].title == "policy.docx" and r.sources[0].source_type == "docx"
    r = ask(settings, "warehouse closes evening")
    assert r.sources[0].title == "notes.txt" and r.sources[0].location_label.startswith("lines")


def test_pdf_chunks_keep_per_page_locators_when_chunks_are_small(tmp_path, settings):
    pdf = write_pdf(tmp_path / "invoice.pdf", ["Quarterly invoice total increased", "Printer toner order"])
    run(dataclasses.replace(settings, chunk_target_chars=40, chunk_overlap_chars=0), pdf)
    assert ask(settings, "quarterly invoice total").sources[0].location_label == "p. 1"
    assert ask(settings, "printer toner order").sources[0].location_label == "p. 2"


def test_manifest_path_defaults_next_to_the_index_and_env_overrides(tmp_path, settings, monkeypatch):
    assert settings.manifest_file == settings.index_path.with_suffix(".manifest.json")
    assert settings.manifest_file.parent == tmp_path
    from app.core.config import get_settings
    monkeypatch.setenv("MANIFEST_PATH", str(tmp_path / "custom.json"))
    assert get_settings().manifest_file == tmp_path / "custom.json"


def test_manifest_records_identity_hash_and_status(tmp_path, settings):
    f = tmp_path / "a.txt"
    f.write_text("hello world of ingestion", encoding="utf-8")
    run(settings, f)
    nodes = list(Manifest.load(settings.manifest_file))
    assert len(nodes) == 1
    n = nodes[0]
    assert n.status == FileStatus.INDEXED and n.file_id == n.root_file_id and n.parent_file_id is None and n.depth == 0
    assert len(n.sha256) == 64 and n.size_bytes == f.stat().st_size and n.chunk_count >= 1 and n.name == "a.txt"
    records = load_index(settings.index_path).records
    assert {r["file_id"] for r in records} == {n.file_id}


def test_second_ingest_merges_instead_of_replacing(tmp_path, settings):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("alpha beta gamma", encoding="utf-8")
    b.write_text("delta epsilon zeta", encoding="utf-8")
    run(settings, a)
    first = load_index(settings.index_path)
    run(settings, b)
    both = load_index(settings.index_path)
    assert len(both) == len(first) + 1
    assert both.records[0]["text"] == first.records[0]["text"] and both.records[0]["file_id"] == first.records[0]["file_id"]
    assert [r["chunk_id"] for r in both.records] == list(range(len(both)))
    assert len(Manifest.load(settings.manifest_file)) == 2


def test_same_filename_different_content_is_never_replaced(tmp_path, settings):
    (tmp_path / "v1").mkdir()
    (tmp_path / "v2").mkdir()
    a, b = tmp_path / "v1" / "report.txt", tmp_path / "v2" / "report.txt"
    a.write_text("budget approved for marketing", encoding="utf-8")
    b.write_text("budget rejected for travel", encoding="utf-8")
    run(settings, a)
    run(settings, b)
    nodes = list(Manifest.load(settings.manifest_file))
    assert len(nodes) == 2 and len({n.file_id for n in nodes}) == 2
    assert {r["text"] for r in load_index(settings.index_path).records} == {"budget approved for marketing", "budget rejected for travel"}


def test_identical_content_under_another_name_is_a_duplicate(tmp_path, settings):
    a, b = tmp_path / "a.txt", tmp_path / "copy_of_a.txt"
    a.write_text("the very same words", encoding="utf-8")
    b.write_text("the very same words", encoding="utf-8")
    first = run(settings, a)
    size_before = len(load_index(settings.index_path))
    second = run(settings, b)
    assert second.outcomes[0].status == FileStatus.DUPLICATE
    assert second.outcomes[0].file_id == first.outcomes[0].file_id  # points at the original
    assert "a.txt" in second.outcomes[0].message
    assert len(load_index(settings.index_path)) == size_before and len(Manifest.load(settings.manifest_file)) == 1


def test_same_file_twice_in_one_run_is_indexed_once(tmp_path, settings):
    a = tmp_path / "a.txt"
    a.write_text("only once please", encoding="utf-8")
    report = run(settings, a, a)
    assert [o.status for o in report.outcomes] == [FileStatus.INDEXED, FileStatus.DUPLICATE]


def test_unsupported_type_is_skipped_and_explained(tmp_path, settings):
    png = tmp_path / "pic.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)
    csv = tmp_path / "t.csv"
    csv.write_text("a,b\n1,2\n", encoding="utf-8")
    report = run(settings, png, csv)
    assert [o.status for o in report.outcomes] == [FileStatus.SKIPPED, FileStatus.SKIPPED]
    assert report.outcomes[0].error_code == ErrorCode.UNSUPPORTED_TYPE and "png" in report.outcomes[0].message
    assert not report.has_failures and not settings.index_path.exists()
    assert {n.status for n in Manifest.load(settings.manifest_file)} == {FileStatus.SKIPPED}


def test_repeating_a_skipped_file_does_not_grow_the_manifest(tmp_path, settings):
    png = tmp_path / "pic.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)
    for _ in range(3):
        run(settings, png)
    assert len(Manifest.load(settings.manifest_file)) == 1


def test_one_bad_file_does_not_stop_the_batch(tmp_path, settings):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4\nnot a pdf")
    good = tmp_path / "good.txt"
    good.write_text("valid content survives", encoding="utf-8")
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    report = run(settings, bad, empty, good)
    assert [o.status for o in report.outcomes] == [FileStatus.FAILED, FileStatus.FAILED, FileStatus.INDEXED]
    assert report.outcomes[0].error_code == ErrorCode.CORRUPT_FILE
    assert report.outcomes[1].error_code == ErrorCode.EMPTY_FILE
    assert report.has_failures and len(load_index(settings.index_path)) == 1


def test_failed_file_can_be_retried_after_fixing(tmp_path, settings):
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"%PDF-1.4\nbroken")
    assert run(settings, p).outcomes[0].status == FileStatus.FAILED
    write_pdf(p, ["now it is a real invoice"])
    assert run(settings, p).outcomes[0].status == FileStatus.INDEXED


def test_missing_file_is_reported_not_raised(tmp_path, settings):
    report = run(settings, tmp_path / "ghost.txt")
    assert report.outcomes[0].status == FileStatus.FAILED and report.outcomes[0].error_code == ErrorCode.NOT_FOUND
    assert not settings.index_path.exists() and not settings.manifest_file.exists()  # nothing to record


def test_file_size_limit_is_enforced_before_reading(tmp_path, settings):
    p = tmp_path / "big.txt"
    p.write_text("x" * 100, encoding="utf-8")
    report = run(dataclasses.replace(settings, max_file_bytes=10), p)
    assert report.outcomes[0].error_code == ErrorCode.FILE_TOO_LARGE


def test_content_type_mismatch_is_flagged(tmp_path, settings):
    p = write_pdf(tmp_path / "actually_pdf.txt", ["secret quarterly numbers"])
    report = run(settings, p)
    assert report.outcomes[0].status == FileStatus.INDEXED
    assert any("does not match" in w for w in report.outcomes[0].warnings)
    assert load_index(settings.index_path).records[0]["source_type"] == "pdf"


def test_embedding_failure_is_recorded_and_index_not_polluted(tmp_path, settings):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("first file text", encoding="utf-8")
    b.write_text("second file text", encoding="utf-8")

    def flaky(texts, st=None):
        if any("second" in t for t in texts):
            raise RuntimeError("Ollama is down")
        return fake_embed(texts)

    report = run(settings, a, b, embed=flaky)
    assert [o.status for o in report.outcomes] == [FileStatus.INDEXED, FileStatus.FAILED]
    assert report.outcomes[1].error_code == ErrorCode.EMBEDDING_FAILED
    assert [r["title"] for r in load_index(settings.index_path).records] == ["a.txt"]
    # b is retried later (a FAILED entry never blocks a retry)
    assert run(settings, b).outcomes[0].status == FileStatus.INDEXED


def test_embedding_model_change_is_caught(tmp_path, settings):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("some text", encoding="utf-8")
    b.write_text("other text", encoding="utf-8")
    run(settings, a)
    report = run(settings, b, embed=lambda texts, st=None: fake_embed(texts, dim=64))
    assert report.outcomes[0].error_code == ErrorCode.EMBEDDING_FAILED and "mismatch" in report.outcomes[0].message


def test_control_characters_in_file_names_are_stripped(tmp_path, settings):
    from app.ingestion.pipeline import display_name
    assert display_name("a\x1b[31mred\x07.txt") == "a[31mred.txt"
    assert display_name("\x00\x01") == "file"


def test_folder_ingest_skips_hidden_files(tmp_path, settings):
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / ".hidden").mkdir()
    (folder / "one.txt").write_text("visible one", encoding="utf-8")
    (folder / "sub" / "two.txt").write_text("visible two", encoding="utf-8")
    (folder / ".hidden" / "x.txt").write_text("hidden", encoding="utf-8")
    (folder / ".secret.txt").write_text("hidden too", encoding="utf-8")
    report = run(settings, folder)
    assert sorted(o.path.name for o in report.outcomes) == ["one.txt", "two.txt"]


def test_folder_over_the_file_limit_is_rejected(tmp_path, settings):
    from app.ingestion.models import IngestionError
    folder = tmp_path / "many"
    folder.mkdir()
    for i in range(5):
        (folder / f"{i}.txt").write_text(f"file {i}", encoding="utf-8")
    with pytest.raises(IngestionError) as info:
        run(dataclasses.replace(settings, max_files_per_root=3), folder)
    assert info.value.code == ErrorCode.LIMIT_EXCEEDED
    assert not settings.index_path.exists()


def test_custom_chunk_size_is_respected(tmp_path, settings):
    p = tmp_path / "long.txt"
    p.write_text("\n\n".join(f"Paragraph number {i} has some words in it." for i in range(60)), encoding="utf-8")
    run(dataclasses.replace(settings, chunk_target_chars=200, chunk_overlap_chars=20), p)
    assert len(load_index(settings.index_path)) > 5


def test_zip_bomb_docx_fails_cleanly(tmp_path, settings):
    from tests.ingest_helpers import write_zip
    p = write_zip(tmp_path / "bomb.docx", {"word/document.xml": b"<w/>", "z.bin": b"\x00" * (20 * 1024 * 1024)})
    report = run(settings, p)
    assert report.outcomes[0].status == FileStatus.FAILED and report.outcomes[0].error_code == ErrorCode.ARCHIVE_BOMB
