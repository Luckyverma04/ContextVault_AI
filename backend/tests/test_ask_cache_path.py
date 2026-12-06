"""The `/ask` endpoint's semantic-cache logic, with every collaborator faked (no database, no Ollama).

Covers: cache hit / miss, ungrounded answers are not stored, nothing stale is stored, administrators
and a disabled cache bypass the cache, a failing cache never breaks `/ask`, and 503/404 mapping.
"""
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi import HTTPException  # noqa: E402

from app.api import main as api_main  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.services.answering import AnswerResult, Source  # noqa: E402
from app.storage.base import StorageError  # noqa: E402

VECTOR = [1.0] + [0.0] * 1023
SOURCE = Source(ref=1, title="lecture.mp4", number="01", start=12.0, end=40.0, score=0.9,
                source_type="video", locator_label="00:12", file_id="f" * 32)


class FakeStore:
    def __init__(self, harness):
        self.h = harness
        self.closed = False

    def ensure_ready(self):
        if self.h.not_ready:
            raise StorageError("PostgreSQL storage is not ready (schema revision is none). Run: python -m app.db init")

    @contextmanager
    def transaction(self, action):
        yield SimpleNamespace(action=action)

    def open_search(self, source=None, *, owner_id=None, include_unowned=False):
        self.h.open_search_calls.append({"owner_id": owner_id, "include_unowned": include_unowned})
        if self.h.empty_index:
            raise StorageError("The PostgreSQL database has no indexed chunks yet.")
        return "INDEX"

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class Harness:
    def __init__(self, monkeypatch):
        self.not_ready = False
        self.empty_index = False
        self.cached = None                       # what get_cached_answer returns
        self.lookup_error = None                 # raise this from get_cached_answer
        self.fingerprints = ["fp-1", "fp-1"]     # values returned by successive fingerprint calls
        self.answer = AnswerResult("fresh answer", sources=[SOURCE], retrieved=[SOURCE], grounded=True)
        self.open_search_calls, self.put_calls, self.get_calls, self.audits, self.messages = [], [], [], [], []
        self.fingerprint_calls = 0
        self.answer_calls = 0
        self.embed_fn = None
        self.embed_calls = 0
        self.store = FakeStore(self)

        monkeypatch.setattr(api_main, "_conversation_for_user", lambda session, cid, user: SimpleNamespace(id=cid))
        monkeypatch.setattr(api_main, "_open_store", lambda settings, owner_id=None: self.store)
        monkeypatch.setattr(api_main.ollama, "embed_query", self._embed)
        monkeypatch.setattr(api_main, "knowledge_fingerprint", self._fingerprint)
        monkeypatch.setattr(api_main, "get_cached_answer", self._get)
        monkeypatch.setattr(api_main, "put_cached_answer", lambda *a, **kw: self.put_calls.append(kw))
        monkeypatch.setattr(api_main, "answer_question", self._answer)
        monkeypatch.setattr(api_main, "add_message", lambda session, conv, **kw: self.messages.append(kw))
        monkeypatch.setattr(api_main, "record_audit", lambda session, **kw: self.audits.append(kw))

    def _embed(self, question, settings):
        self.embed_calls += 1
        return VECTOR

    def _fingerprint(self, session, owner_id, settings):
        value = self.fingerprints[min(self.fingerprint_calls, len(self.fingerprints) - 1)]
        self.fingerprint_calls += 1
        return value

    def _get(self, session, **kw):
        self.get_calls.append(kw)
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.cached

    def _answer(self, question, index, settings, embed_query_fn=None, **kw):
        self.answer_calls += 1
        self.embed_fn = embed_query_fn
        return self.answer

    def ask(self, *, admin=False, enabled=True, question="What is covered?"):
        user = SimpleNamespace(id=uuid.uuid4(), is_admin=admin)
        settings = Settings(storage_backend="postgres", semantic_cache_enabled=enabled)
        session = FakeSession()
        self.session = session
        return api_main.ask(uuid.uuid4(), api_main.AskRequest(question=question), user, session, settings)


@pytest.fixture
def h(monkeypatch):
    return Harness(monkeypatch)


def test_cache_hit_skips_retrieval_and_the_llm(h):
    h.cached = AnswerResult("cached answer", sources=[SOURCE], retrieved=[SOURCE], grounded=True)
    out = h.ask()
    assert out["answer"] == "cached answer" and out["grounded"] is True
    assert h.answer_calls == 0 and h.open_search_calls == [] and h.put_calls == []
    assert h.audits[-1]["metadata"]["cache_hit"] is True
    assert h.session.commits == 1 and h.store.closed


def test_fingerprint_is_computed_once_on_a_hit(h):
    h.cached = AnswerResult("cached answer", grounded=True)
    h.ask()
    assert h.fingerprint_calls == 1


def test_miss_answers_and_stores_a_grounded_answer(h):
    out = h.ask()
    assert out["answer"] == "fresh answer"
    assert h.answer_calls == 1 and len(h.put_calls) == 1
    assert h.put_calls[0]["fingerprint"] == "fp-1" and h.put_calls[0]["query_vector"] is VECTOR
    assert h.audits[-1]["metadata"]["cache_hit"] is False


def test_the_question_is_embedded_only_once(h):
    h.ask()
    assert h.embed_calls == 1
    assert h.embed_fn("anything", None) is VECTOR  # retrieval reuses the cache lookup's vector


def test_ungrounded_answers_are_never_cached(h):
    h.answer = AnswerResult("I could not find that.", grounded=False)
    out = h.ask()
    assert out["grounded"] is False and h.put_calls == []


def test_nothing_is_stored_if_the_knowledge_base_changed_while_answering(h):
    h.fingerprints = ["fp-before", "fp-after"]
    h.ask()
    assert h.answer_calls == 1 and h.put_calls == []


def test_administrators_bypass_the_cache(h):
    h.ask(admin=True)
    assert h.embed_calls == 0 and h.get_calls == [] and h.put_calls == []
    assert h.open_search_calls == [{"owner_id": None, "include_unowned": True}]


def test_disabled_cache_is_never_consulted_and_search_is_owner_scoped(h):
    h.ask(enabled=False)
    assert h.embed_calls == 0 and h.get_calls == [] and h.put_calls == [] and h.fingerprint_calls == 0
    assert h.open_search_calls[0]["owner_id"] is not None and h.open_search_calls[0]["include_unowned"] is False


def test_a_failing_cache_lookup_does_not_break_ask(h):
    h.lookup_error = StorageError("PostgreSQL error while checking semantic answer cache: boom")
    out = h.ask()
    assert out["answer"] == "fresh answer"
    assert h.put_calls == []  # no usable fingerprint, so nothing is stored either


def test_sources_include_timestamp_metadata(h):
    out = h.ask()
    cite = out["sources"][0]
    assert cite["start"] == 12.0 and cite["end"] == 40.0 and cite["locator_label"] == "00:12"
    assert h.messages[-1]["citations"][0]["source_type"] == "video"


def test_database_not_ready_is_503_and_the_store_is_closed(h):
    h.not_ready = True
    with pytest.raises(HTTPException) as exc:
        h.ask()
    assert exc.value.status_code == 503 and h.store.closed
    assert h.embed_calls == 0 and h.get_calls == []  # no cache query before the database is ready


def test_empty_index_is_404(h):
    h.empty_index = True
    with pytest.raises(HTTPException) as exc:
        h.ask(enabled=False)
    assert exc.value.status_code == 404 and h.session.rollbacks == 1
