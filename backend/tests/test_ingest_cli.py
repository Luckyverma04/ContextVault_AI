import dataclasses

from app import cli
from app.ingestion.manifest import Manifest
from app.services import ollama
from app.services.answering import answer_question
from app.services.index_store import load_index
from app.services.transcripts import Transcript, save_transcript
from tests.conftest import fake_embed, fake_embed_query
from tests.ingest_helpers import write_docx, write_pdf


def setup_cli(monkeypatch, settings):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(ollama, "embed_texts", fake_embed)


def patch_answers(monkeypatch, reply):
    real = answer_question
    monkeypatch.setattr(
        cli, "answer_question",
        lambda q, idx, st: real(q, idx, dataclasses.replace(st, min_score=0.2), fake_embed_query, lambda p, s: reply),
    )


def test_ingest_then_ask_shows_page_citation(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    pdf = write_pdf(tmp_path / "handbook.pdf", ["Employees receive twenty vacation days each year"])
    assert cli.main(["ingest", str(pdf)]) == 0
    out = capsys.readouterr().out
    assert "[indexed  ] handbook.pdf" in out and "Indexed 1 file(s)" in out

    patch_answers(monkeypatch, "Twenty days [1].")
    assert cli.main(["ask", "vacation", "days", "employees"]) == 0
    out = capsys.readouterr().out
    assert "Twenty days [1]." in out and "handbook.pdf · p. 1" in out and "00:00" not in out


def test_ingest_reports_failures_with_exit_code_1(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4\nbroken")
    good = tmp_path / "ok.txt"
    good.write_text("fine content", encoding="utf-8")
    assert cli.main(["ingest", str(bad), str(good)]) == 1
    out = capsys.readouterr().out
    assert "[failed   ] bad.pdf" in out and "[indexed  ] ok.txt" in out and "1 failed" in out


def test_ingest_duplicate_and_skipped_are_not_errors(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    a = tmp_path / "a.txt"
    a.write_text("same words", encoding="utf-8")
    b = tmp_path / "b.txt"
    b.write_text("same words", encoding="utf-8")
    png = tmp_path / "x.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    assert cli.main(["ingest", str(a), str(b), str(png)]) == 0
    assert "1 duplicate, 1 skipped, 0 failed" in capsys.readouterr().out


def test_ingest_missing_path_fails_cleanly(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    assert cli.main(["ingest", str(tmp_path / "nope.pdf")]) == 1
    assert "File not found" in capsys.readouterr().out


def test_ingest_oversized_folder_gives_friendly_error(monkeypatch, settings, tmp_path, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: dataclasses.replace(settings, max_files_per_root=1))
    monkeypatch.setattr(ollama, "embed_texts", fake_embed)
    folder = tmp_path / "f"
    folder.mkdir()
    for i in range(3):
        (folder / f"{i}.txt").write_text(f"x{i}", encoding="utf-8")
    assert cli.main(["ingest", str(folder)]) == 1
    assert "limit is 1" in capsys.readouterr().err


def test_ingest_chunk_options_are_applied(monkeypatch, settings, tmp_path):
    setup_cli(monkeypatch, settings)
    p = tmp_path / "long.txt"
    p.write_text("\n\n".join(f"Sentence number {i} of the long file." for i in range(40)), encoding="utf-8")
    assert cli.main(["ingest", str(p), "--chunk-chars", "150", "--chunk-overlap", "0"]) == 0
    assert len(load_index(settings.index_path)) > 5


def test_legacy_embed_keeps_documents_added_by_ingest(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    doc = write_docx(tmp_path / "policy.docx", paragraphs=["Employees receive twenty vacation days."])
    assert cli.main(["ingest", str(doc)]) == 0
    save_transcript(Transcript("video_05", "05", [
        {"start": 0, "end": 5, "text": "customers reported slow loading on the checkout page"}], ""), settings.transcripts_dir)
    capsys.readouterr()

    assert cli.main(["embed"]) == 0
    assert "Indexed 1 chunks from 1 videos" in capsys.readouterr().out.replace("\r", "")
    titles = [r["title"] for r in load_index(settings.index_path).records]
    assert titles == ["video_05", "policy.docx"]

    # running embed again replaces only the video part: no duplicates pile up
    assert cli.main(["embed"]) == 0
    assert [r["title"] for r in load_index(settings.index_path).records] == ["video_05", "policy.docx"]
    assert list(Manifest.load(settings.manifest_file))[0].name == "policy.docx"


def test_embed_fails_fast_if_existing_index_is_unreadable(monkeypatch, settings, capsys):
    setup_cli(monkeypatch, settings)
    save_transcript(Transcript("video_01", "01", [{"start": 0, "end": 5, "text": "hello there"}], ""), settings.transcripts_dir)
    import joblib
    joblib.dump({"version": 99, "records": [], "embeddings": []}, settings.index_path)
    calls = []
    monkeypatch.setattr(ollama, "embed_texts", lambda *a: calls.append(1) or fake_embed(*a))
    assert cli.main(["embed"]) == 1
    assert "newer" in capsys.readouterr().err and calls == []  # nothing was embedded


def test_legacy_embed_without_documents_is_byte_for_byte_the_old_behaviour(monkeypatch, settings, capsys):
    setup_cli(monkeypatch, settings)
    save_transcript(Transcript("video_01", "01", [{"start": 0, "end": 5, "text": "hello there"}], ""), settings.transcripts_dir)
    assert cli.main(["embed"]) == 0
    assert capsys.readouterr().out.strip() == f"Indexed 1 chunks from 1 videos -> {settings.index_path}"
    assert not settings.manifest_file.exists()


def test_mixed_ask_prints_timestamps_for_video_and_pages_for_documents(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    save_transcript(Transcript("video_05", "05", [
        {"start": 0, "end": 5, "text": "invoice totals were reviewed in the meeting"}], ""), settings.transcripts_dir)
    assert cli.main(["embed"]) == 0
    pdf = write_pdf(tmp_path / "invoices.pdf", ["invoice totals for the quarter"])
    assert cli.main(["ingest", str(pdf)]) == 0
    capsys.readouterr()
    patch_answers(monkeypatch, "Both mention totals [1] [2].")
    assert cli.main(["ask", "invoice", "totals"]) == 0
    out = capsys.readouterr().out
    assert "video_05 · 00:00 - 00:05" in out and "invoices.pdf · p. 1" in out


def test_ask_source_limits_search_to_one_file(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    save_transcript(Transcript("video_05", "05", [
        {"start": 0, "end": 5, "text": "projects discussed in the planning meeting"}], ""), settings.transcripts_dir)
    assert cli.main(["embed"]) == 0
    pdf = write_pdf(tmp_path / "Resume.pdf", ["projects built: StayNearEV and Mergx"])
    assert cli.main(["ingest", str(pdf)]) == 0
    capsys.readouterr()
    patch_answers(monkeypatch, "Projects [1].")
    assert cli.main(["ask", "projects", "--source", "resume"]) == 0
    out = capsys.readouterr().out
    assert "Resume.pdf" in out and "video_05" not in out
    from app.services.index_store import filter_index
    full = load_index(settings.index_path)
    assert len(full) == 2 and len(filter_index(full, "RESUME")) == 1  # case-insensitive; full index untouched


def test_ask_source_with_no_match_lists_available_files(monkeypatch, settings, tmp_path, capsys):
    setup_cli(monkeypatch, settings)
    pdf = write_pdf(tmp_path / "Resume.pdf", ["hello"])
    assert cli.main(["ingest", str(pdf)]) == 0
    capsys.readouterr()
    assert cli.main(["ask", "x", "--source", "invoice"]) == 1
    err = capsys.readouterr().err
    assert "No indexed file matches 'invoice'" in err and "Resume.pdf" in err


def test_legacy_commands_still_registered():
    parser = cli.build_parser()
    for cmd in (["extract"], ["transcribe"], ["embed"], ["ask", "q"], ["ingest", "f.txt"]):
        assert parser.parse_args(cmd).func is not None
