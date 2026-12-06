"""Semantic cache lookup/store rules, against a fake session (no database).

Checks the similarity threshold, that the lookup is filtered by owner + fingerprint + expiry, and that
storing sets an expiry and removes stale entries. The real PostgreSQL behaviour (the fingerprint query,
the exact vector scan) is covered by tests/test_db_postgres_integration.py when TEST_DATABASE_URL is set.
"""
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("pgvector")

from sqlalchemy.dialects import postgresql  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.services.answering import AnswerResult, Source  # noqa: E402
from app.services.semantic_cache import get_cached_answer, put_cached_answer  # noqa: E402

VECTOR = [1.0] + [0.0] * 1023
OWNER = uuid.uuid4()
SETTINGS = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.96, semantic_cache_ttl_seconds=600)
SOURCE_DICT = {"ref": 1, "title": "doc.pdf", "number": "01", "start": 0.0, "end": 0.0, "score": 0.9,
               "source_type": "pdf", "locator_label": "page 3", "file_id": "f" * 32}


class FakeSession:
    def __init__(self, row=None):
        self.row = row
        self.statements = []
        self.added = []

    def execute(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return SimpleNamespace(first=lambda: self.row)

    def add(self, obj):
        self.added.append(obj)


def entry():
    return SimpleNamespace(answer="cached", grounded=True, sources=[SOURCE_DICT], retrieved_sources=[SOURCE_DICT])


def sql(statement):
    return str(statement.compile(dialect=postgresql.dialect()))


def lookup(session, settings=SETTINGS, vector=VECTOR):
    return get_cached_answer(session, owner_id=OWNER, query_vector=vector, fingerprint="fp", settings=settings)


def test_similar_enough_question_is_a_hit_and_rebuilds_the_sources():
    result = lookup(FakeSession(row=(entry(), 0.01)))  # similarity 0.99 >= 0.96
    assert result.answer == "cached" and result.grounded is True
    assert result.sources[0].locator_label == "page 3" and result.sources[0].source_type == "pdf"


def test_a_question_below_the_threshold_is_a_miss():
    assert lookup(FakeSession(row=(entry(), 0.10))) is None  # similarity 0.90 < 0.96


def test_no_matching_row_is_a_miss():
    assert lookup(FakeSession(row=None)) is None


def test_lookup_is_filtered_by_owner_fingerprint_and_expiry():
    session = FakeSession(row=None)
    lookup(session)
    query = sql(session.statements[-1])
    assert "semantic_cache_entries.owner_id =" in query
    assert "semantic_cache_entries.knowledge_fingerprint =" in query
    assert "semantic_cache_entries.expires_at >" in query  # expired entries are never returned


def test_disabled_cache_never_queries():
    session = FakeSession(row=(entry(), 0.0))
    assert lookup(session, Settings(semantic_cache_enabled=False)) is None
    assert session.statements == []


def test_all_zero_query_vector_is_never_matched_or_stored():
    session = FakeSession(row=(entry(), 0.0))
    assert lookup(session, vector=[0.0] * 1024) is None and session.statements == []
    put_cached_answer(session, owner_id=OWNER, question="q", query_vector=[0.0] * 1024, fingerprint="fp",
                      result=AnswerResult("a"), settings=SETTINGS)
    assert session.added == []


def test_storing_sets_an_expiry_and_removes_stale_entries():
    session = FakeSession()
    put_cached_answer(session, owner_id=OWNER, question="q", query_vector=VECTOR, fingerprint="fp-new",
                      result=AnswerResult("a", sources=[Source(1, "doc.pdf", "01", 0.0, 0.0, 0.9)], grounded=True),
                      settings=SETTINGS)
    assert len(session.added) == 1
    stored = session.added[0]
    assert stored.knowledge_fingerprint == "fp-new" and stored.owner_id == OWNER and stored.answer == "a"
    remaining = (stored.expires_at - datetime.now(timezone.utc)).total_seconds()
    assert 0 < remaining <= 600  # TTL from settings
    cleanup = sql(session.statements[0])
    assert cleanup.startswith("DELETE FROM semantic_cache_entries")
    assert "expires_at <=" in cleanup and "knowledge_fingerprint !=" in cleanup  # expired OR for an older knowledge base


def test_disabled_cache_never_stores():
    session = FakeSession()
    put_cached_answer(session, owner_id=OWNER, question="q", query_vector=VECTOR, fingerprint="fp",
                      result=AnswerResult("a"), settings=Settings(semantic_cache_enabled=False))
    assert session.added == [] and session.statements == []
