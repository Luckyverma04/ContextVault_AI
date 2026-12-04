"""Backend-provided search (PostgreSQL) plugs into the unchanged retrieval/answering pipeline."""
import dataclasses

import numpy as np

from app import cli
from app.services.answering import NOT_FOUND, answer_question
from app.services.index_store import Index
from app.services.retrieval import Hit, search
from app.storage.textmatch import LIKE_ESCAPE, escape_like
from tests.conftest import fake_embed_query


class FakeBackendIndex:
    """What PgSearchIndex looks like from the outside: len() and search()."""

    def __init__(self, hits, total=3):
        self.hits, self.total, self.calls = hits, total, []

    def __len__(self):
        return self.total

    def search(self, query_vector, top_k, min_score):
        self.calls.append((top_k, min_score))
        return self.hits


VIDEO = {"chunk_id": 0, "title": "video_05", "number": "05", "start": 0.0, "end": 5.0, "text": "slow checkout"}
PDF = {"chunk_id": 1, "title": "handbook.pdf", "number": "handbook.pdf", "start": 0.0, "end": 0.0,
       "text": "refund policy", "chunk_key": "f1:0", "file_id": "f1", "root_file_id": "f1",
       "source_type": "pdf", "locator": {"page_start": 3, "page_end": 3}}


def test_search_delegates_to_a_backend_that_provides_search():
    index = FakeBackendIndex([Hit(0.9, VIDEO)])
    hits = search(index, np.ones(4, dtype=np.float32), top_k=5, min_score=0.35)
    assert hits == [Hit(0.9, VIDEO)] and index.calls == [(5, 0.35)]


def test_top_k_zero_never_reaches_the_backend():
    index = FakeBackendIndex([Hit(0.9, VIDEO)])
    assert search(index, np.ones(4, dtype=np.float32), top_k=0, min_score=0.0) == []
    assert index.calls == []


def test_plain_index_is_not_affected():
    empty = Index(records=[], embeddings=np.zeros((0, 3), dtype=np.float32))
    assert not hasattr(empty, "search") and search(empty, np.ones(3, dtype=np.float32), 5, 0.0) == []


def test_answer_question_works_unchanged_on_a_backend_index(settings):
    index = FakeBackendIndex([Hit(0.8, PDF), Hit(0.7, VIDEO)])
    result = answer_question("refunds?", index, settings, fake_embed_query, lambda p, s: "Refunds take 5 days [1][2].")
    assert result.grounded and [s.ref for s in result.sources] == [1, 2]
    pdf, video = result.sources
    assert (pdf.title, pdf.source_type, pdf.location_label, pdf.file_id) == ("handbook.pdf", "pdf", "p. 3", "f1")
    assert (video.title, video.source_type, video.location_label) == ("video_05", "video", "00:00 - 00:05")


def test_no_backend_hits_means_not_found_without_calling_the_llm(settings):
    def boom(prompt, s):
        raise AssertionError("LLM must not be called")

    result = answer_question("anything", FakeBackendIndex([]), settings, fake_embed_query, boom)
    assert result.answer == NOT_FOUND and not result.grounded


# ---- LIKE escaping ---------------------------------------------------------------------------------
def test_escape_like_neutralises_wildcards():
    assert escape_like("100%_done") == "100\\%\\_done"
    assert escape_like("plain.txt") == "plain.txt"
    assert escape_like("a\\b") == "a\\\\b"
    assert escape_like("") == "" and LIKE_ESCAPE == "\\"


def test_escape_like_order_does_not_double_escape():
    # The escape character must be doubled FIRST, otherwise the backslashes added for % and _ are doubled too.
    assert escape_like("\\%") == "\\\\\\%"


# ---- CLI ask uses the store lifecycle ----------------------------------------------------------------
class FakeStore:
    location = "fake"

    def __init__(self, index):
        self.index, self.sources, self.closed = index, [], False

    def open_search(self, source=None):
        self.sources.append(source)
        return self.index

    def close(self):
        self.closed = True


def test_cli_ask_passes_source_and_closes_the_store(monkeypatch, settings, capsys):
    store = FakeStore(FakeBackendIndex([Hit(0.8, PDF)]))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_store", lambda s: store)
    real = answer_question
    monkeypatch.setattr(cli, "answer_question",
                        lambda q, idx, st: real(q, idx, st, fake_embed_query, lambda p, s: "Five days [1]."))
    assert cli.main(["ask", "--source", "hand", "--top-k", "3", "refund", "time"]) == 0
    out = capsys.readouterr().out
    assert store.sources == ["hand"] and store.closed
    assert "Five days [1]." in out and "handbook.pdf" in out and "p. 3" in out
    assert store.index.calls == [(3, settings.min_score)]  # --top-k reached the backend search once


def test_cli_ask_closes_the_store_even_when_the_search_fails(monkeypatch, settings, capsys):
    class Broken(FakeStore):
        def open_search(self, source=None):
            raise RuntimeError("database is unreachable")

    store = Broken(None)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "get_store", lambda s: store)
    assert cli.main(["ask", "x"]) == 1
    assert "database is unreachable" in capsys.readouterr().err and store.closed
