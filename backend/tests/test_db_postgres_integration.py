"""Integration tests against a real PostgreSQL + pgvector database.

Skipped unless TEST_DATABASE_URL is set (set REQUIRE_PG_TESTS=1 to make a missing URL an error instead).
They run inside a throw-away schema that is dropped afterwards (see tests/pg_support.py). Use a
DEDICATED test database or Neon branch and Neon's DIRECT (non "-pooler") connection string:

    $env:TEST_DATABASE_URL = "postgresql://user:pass@ep-xxxx.region.aws.neon.tech/neondb?sslmode=require"
    $env:REQUIRE_PG_TESTS = "1"
    python -m pytest tests/test_db_postgres_integration.py -v -rs
"""
import pytest

from tests.pg_support import RUN_PG, SCHEMA_PREFIX, requires_pg, schema_engine

pytestmark = requires_pg

if RUN_PG:
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext
    from sqlalchemy import func, select, text
    from sqlalchemy.exc import DataError, IntegrityError, ProgrammingError
    from sqlalchemy.orm import Session

    from app.db.base import Base
    from app.db.health import check_database
    from app.db.init_db import alembic_config, init_database, run_migrations
    from app.db.models import Chunk, ChunkEmbedding, Document, User
    from app.services.answering import AnswerResult
    from app.services.semantic_cache import get_cached_answer, knowledge_fingerprint, put_cached_answer
    from app.core.config import Settings
    from app.db.session import session_scope, create_session_factory


def vec(i: int, dim: int = 1024) -> list[float]:
    v = [0.0] * dim
    v[i % dim] = 1.0
    return v


@pytest.fixture(scope="module")
def engine():
    with schema_engine() as eng:  # creates + migrates a throw-away schema, drops it afterwards
        # Safety net: everything below must run in the throw-away schema, never in another schema
        # that happens to be on the search_path (e.g. an already-migrated "public").
        with eng.connect() as conn:
            current = conn.execute(text("SELECT current_schema()")).scalar_one()
            found = {r[0] for r in conn.execute(text(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"))}
        assert current.startswith(SCHEMA_PREFIX) and {"users", "documents", "chunks", "chunk_embeddings", "alembic_version"} <= found, found
        yield eng


@pytest.fixture
def session(engine):
    with Session(engine) as s:
        yield s
        s.rollback()
        s.execute(text("TRUNCATE users, documents CASCADE"))
        s.commit()


def make_doc(file_id="a" * 32, **kw):
    return Document(file_id=file_id, root_file_id=kw.pop("root_file_id", file_id), name="f.pdf", source_path="/f.pdf",
                    source_type="pdf", size_bytes=1, sha256="0" * 64, status="indexed", **kw)


def add_chunk(session, doc, ordinal, text_, vector=None, **kw):
    chunk = Chunk(file_id=doc.file_id, root_file_id=doc.root_file_id, chunk_key=f"{doc.file_id}:{ordinal}",
                  title=doc.name, number=doc.name, text=text_, source_type="pdf", locator=kw.pop("locator", {}), **kw)
    chunk.embedding = ChunkEmbedding(embedding=vector or vec(ordinal), model="bge-m3")
    session.add(chunk)
    return chunk


def test_health_check_reports_ok(engine):
    report = check_database(engine)
    assert report.ok, report.to_dict()
    assert report.pgvector_installed and report.schema_up_to_date and not report.missing_tables


def test_semantic_cache_is_owner_scoped_and_invalidates_on_owner_change(session):
    user_one = User(email="cache-one@example.com", password_hash="hash")
    user_two = User(email="cache-two@example.com", password_hash="hash")
    session.add_all([user_one, user_two])
    session.flush()
    first = make_doc("1" * 32, owner_id=user_one.id)
    second = make_doc("2" * 32, owner_id=user_two.id)
    session.add_all([first, second])
    session.flush()
    add_chunk(session, first, 0, "owner one passage", owner_id=user_one.id)
    add_chunk(session, second, 0, "owner two passage", owner_id=user_two.id)
    session.commit()

    settings = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.9)
    query = vec(0)
    fingerprint = knowledge_fingerprint(session, user_one.id, settings)
    put_cached_answer(
        session, owner_id=user_one.id, question="What is here?", query_vector=query,
        fingerprint=fingerprint, result=AnswerResult("cached", grounded=True), settings=settings,
    )
    session.commit()
    assert get_cached_answer(
        session, owner_id=user_one.id, query_vector=query, fingerprint=fingerprint, settings=settings
    ).answer == "cached"
    assert get_cached_answer(
        session, owner_id=user_two.id, query_vector=query, fingerprint=fingerprint, settings=settings
    ) is None

    # Another user's changes do not invalidate user one's cache.
    extra = make_doc("3" * 32, owner_id=user_two.id)
    session.add(extra)
    session.commit()
    assert knowledge_fingerprint(session, user_one.id, settings) == fingerprint

    # A visible change for the owner produces a new fingerprint and a cache miss.
    chunk = session.execute(select(Chunk).where(Chunk.owner_id == user_one.id)).scalar_one()
    chunk.text = "edited in place"
    session.commit()
    changed = knowledge_fingerprint(session, user_one.id, settings)
    assert changed != fingerprint
    assert get_cached_answer(
        session, owner_id=user_one.id, query_vector=query, fingerprint=changed, settings=settings
    ) is None


def test_init_is_idempotent(engine):
    assert init_database(engine).ok and init_database(engine).ok


def test_models_match_migration_no_drift(engine):
    with engine.connect() as conn:
        ctx = MigrationContext.configure(
            conn, opts={"compare_type": True, "include_object": lambda o, n, t, r, c: not (t == "table" and n == "alembic_version")})
        diff = compare_metadata(ctx, Base.metadata)
    assert diff == []


def test_ownership_columns_are_nullable_for_legacy_rows(session):
    session.add(Document(file_id="legacy", root_file_id="legacy", name="legacy.txt", source_path="",
                         source_type="txt", size_bytes=0, sha256="", status="indexed", depth=0, chunk_count=0))
    session.add(Chunk(title="legacy", number="", text="old row"))
    session.commit()
    assert session.execute(select(func.count()).select_from(Document).where(Document.owner_id.is_(None))).scalar_one() == 1
    assert session.execute(select(func.count()).select_from(Chunk).where(Chunk.owner_id.is_(None))).scalar_one() == 1


def _current_revision(engine):
    from sqlalchemy.exc import OperationalError

    for attempt in range(3):  # remote Neon can drop an idle pooled connection; retry on a fresh one
        try:
            with engine.connect() as conn:
                return MigrationContext.configure(conn).get_current_revision()
        except OperationalError:
            engine.dispose()
            if attempt == 2:
                raise


def test_upgrade_from_0001_to_0002():
    with schema_engine(migrate=False) as eng:
        run_migrations(eng, "0001_initial")
        assert _current_revision(eng) == "0001_initial"

        run_migrations(eng, "0002_multi_user_foundation")
        assert _current_revision(eng) == "0002_multi_user_foundation"
        with eng.connect() as conn:
            assert conn.execute(text(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = 'users'"
            )).scalar_one() == 1
            assert conn.execute(text(
                "SELECT is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'documents' "
                "AND column_name = 'owner_id'"
            )).scalar_one() == "YES"


def test_downgrade_from_0002_to_0001():
    with schema_engine() as eng:
        command.downgrade(alembic_config(eng), "0001_initial")
        assert _current_revision(eng) == "0001_initial"
        with eng.connect() as conn:
            assert conn.execute(text(
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = 'users'"
            )).scalar_one() == 0
            assert conn.execute(text(
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name IN ('documents', 'chunks') "
                "AND column_name = 'owner_id'"
            )).scalar_one() == 0


def test_owned_document_and_chunk_insertion(session):
    user = User(email="owner@example.com", password_hash="hash")
    session.add(user)
    session.flush()

    doc = make_doc(owner_id=user.id)
    chunk = add_chunk(session, doc, 0, "owned", owner_id=user.id)
    session.add(doc)
    session.commit()

    assert session.get(Document, doc.file_id).owner_id == user.id
    assert session.get(Chunk, chunk.id).owner_id == user.id


def test_composite_owner_file_fk_rejects_mismatch(session):
    owner = User(email="owner@example.com", password_hash="hash")
    other = User(email="other@example.com", password_hash="hash")
    session.add_all([owner, other])
    session.flush()
    doc = make_doc(owner_id=owner.id)
    session.add(doc)
    session.flush()

    bad_chunk = Chunk(file_id=doc.file_id, root_file_id=doc.root_file_id,
                      chunk_key="mismatch", title="t", number="n", text="bad",
                      owner_id=other.id)
    session.add(bad_chunk)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_user_delete_sets_owned_rows_null(session):
    user = User(email="delete@example.com", password_hash="hash")
    session.add(user)
    session.flush()
    doc = make_doc(owner_id=user.id)
    chunk = add_chunk(session, doc, 0, "owned", owner_id=user.id)
    session.add(doc)
    session.commit()

    session.delete(session.get(User, user.id))
    session.commit()
    assert session.get(Document, doc.file_id).owner_id is None
    assert session.get(Chunk, chunk.id).owner_id is None


def test_migration_roles_require_create_role_and_are_idempotent():
    with schema_engine(migrate=False) as eng:
        with eng.connect() as conn:
            can_create_roles = conn.execute(text(
                "SELECT rolcreaterole FROM pg_roles WHERE rolname = current_user"
            )).scalar_one()
        assert can_create_roles, "the migration role must have CREATEROLE"

        run_migrations(eng, "0001_initial")
        run_migrations(eng, "head")
        command.downgrade(alembic_config(eng), "0001_initial")
        run_migrations(eng, "head")

        with eng.connect() as conn:
            roles = set(conn.execute(text(
                "SELECT rolname FROM pg_roles "
                "WHERE rolname IN ('contextvault_owner', 'contextvault_app')"
            )).scalars())
        assert roles == {"contextvault_owner", "contextvault_app"}


def test_expected_indexes_present(engine, session):
    rows = session.execute(text(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema()")).all()
    defs = {n: d for n, d in rows}
    assert "USING hnsw" in defs["ix_chunk_embeddings_embedding_hnsw"] and "vector_cosine_ops" in defs["ix_chunk_embeddings_embedding_hnsw"]
    assert "USING gin" in defs["ix_chunks_text_search"]
    assert "USING gin" in defs["ix_chunks_locator"] and "USING gin" in defs["ix_chunks_metadata"]
    assert "uq_chunks_chunk_key" in defs


def test_insert_and_record_round_trip_with_jsonb(session):
    doc = make_doc()
    chunk = add_chunk(session, doc, 0, "alpha beta", locator={"page_start": 2, "section": "Intro"})
    session.add(doc)
    session.commit()
    session.expire_all()
    row = session.execute(select(Chunk)).scalar_one()
    record = row.to_record()
    assert record["locator"] == {"page_start": 2, "section": "Intro"}
    assert record["chunk_key"] == f"{'a' * 32}:0" and record["source_type"] == "pdf"
    assert session.execute(
        select(func.count())
        .select_from(Document)
        .join(Chunk, Chunk.file_id == Document.file_id)
        .where(Chunk.locator["page_start"].astext == "2")
    ).scalar_one() == 1


def test_documents_round_trip_manifest_dict(session):
    session.add(make_doc(warnings=["w1"]))
    session.commit()
    session.expire_all()
    data = session.get(Document, "a" * 32).to_dict()
    assert data["warnings"] == ["w1"] and data["status"] == "indexed"


def test_vector_cosine_nearest_neighbour(session):
    doc = make_doc()
    for i in range(4):
        add_chunk(session, doc, i, f"chunk number {i}")
    session.add(doc)
    session.commit()
    query = vec(2)
    distance = ChunkEmbedding.embedding.cosine_distance(query)
    top = session.execute(select(Chunk.text, distance).join(ChunkEmbedding, ChunkEmbedding.chunk_pk == Chunk.id)
                          .order_by(distance).limit(1)).one()
    assert top.text == "chunk number 2" and top[1] == pytest.approx(0.0, abs=1e-6)


def test_full_text_search(session):
    doc = make_doc()
    add_chunk(session, doc, 0, "the quarterly revenue grew")
    add_chunk(session, doc, 1, "completely unrelated sentence")
    session.add(doc)
    session.commit()
    hits = session.execute(select(Chunk.text).where(
        Chunk.text_search.op("@@")(func.plainto_tsquery("simple", "revenue")))).scalars().all()
    assert hits == ["the quarterly revenue grew"]


def test_database_rejects_wrong_vector_dimension_even_without_the_python_check(session):
    doc = make_doc()
    chunk = add_chunk(session, doc, 0, "x")
    session.add(doc)
    session.commit()
    with pytest.raises((DataError, ProgrammingError, Exception)) as exc:
        session.execute(text("INSERT INTO chunk_embeddings (chunk_pk, embedding) VALUES (:id, :v)"),
                        {"id": chunk.id + 1000, "v": "[" + ",".join(["0"] * 256) + "]"})
    assert "dimension" in str(exc.value).lower() or "foreign key" in str(exc.value).lower()
    session.rollback()
    with pytest.raises(Exception) as exc2:
        session.execute(text("INSERT INTO chunk_embeddings (chunk_pk, embedding) VALUES (:id, :v)"),
                        {"id": chunk.id, "v": "[" + ",".join(["0"] * 256) + "]"})
    assert "expected 1024 dimensions" in str(exc2.value)


def test_chunk_key_must_be_unique_but_null_keys_may_repeat(session):
    doc = make_doc()
    session.add(doc)
    session.add_all([Chunk(title="v", number="1", text="a"), Chunk(title="v", number="1", text="b")])
    session.commit()  # two legacy-style rows with NULL chunk_key are fine
    add_chunk(session, doc, 0, "one")
    session.commit()
    session.add(Chunk(file_id=doc.file_id, chunk_key=f"{doc.file_id}:0", title="t", number="n", text="dup"))
    with pytest.raises(IntegrityError):
        session.commit()


def test_deleting_document_cascades_to_chunks_and_embeddings(session):
    doc = make_doc()
    add_chunk(session, doc, 0, "one")
    session.add(doc)
    session.commit()
    session.delete(session.get(Document, doc.file_id))
    session.commit()
    for table in ("chunks", "chunk_embeddings"):
        assert session.execute(text(f"SELECT count(*) FROM {table}")).scalar_one() == 0


def test_status_check_constraint(session):
    session.add(make_doc())
    session.commit()
    session.execute(text("UPDATE documents SET status = 'indexed'"))
    with pytest.raises(IntegrityError):
        session.execute(text("UPDATE documents SET status = 'bogus'"))
    session.rollback()


def test_session_scope_commits_and_rolls_back(engine):
    factory = create_session_factory(engine)
    with session_scope(factory) as s:
        s.add(make_doc("b" * 32))
    with pytest.raises(RuntimeError):
        with session_scope(factory) as s:
            s.add(make_doc("c" * 32))
            s.flush()
            raise RuntimeError("boom")
    with Session(engine) as s:
        ids = {d.file_id for d in s.execute(select(Document)).scalars()}
        s.execute(text("TRUNCATE documents CASCADE"))
        s.commit()
    assert ids == {"b" * 32}


def test_downgrade_then_upgrade(engine):
    command.downgrade(alembic_config(engine), "base")
    assert not check_database(engine).ok and check_database(engine).missing_tables
    run_migrations(engine)
    assert check_database(engine).ok


def test_semantic_cache_drops_entries_for_older_knowledge_and_ignores_the_ollama_url(session):
    user = User(email="cache-stale@example.com", password_hash="hash")
    session.add(user)
    session.flush()
    doc = make_doc("4" * 32, owner_id=user.id)
    session.add(doc)
    session.flush()
    add_chunk(session, doc, 0, "passage", owner_id=user.id)
    session.commit()

    settings = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.9)
    # The fingerprint does not depend on where Ollama runs, only on the models and settings.
    moved = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.9, ollama_url="http://ollama:11434")
    old = knowledge_fingerprint(session, user.id, settings)
    assert knowledge_fingerprint(session, user.id, moved) == old

    put_cached_answer(session, owner_id=user.id, question="q1", query_vector=vec(0), fingerprint=old,
                      result=AnswerResult("old", grounded=True), settings=settings)
    session.commit()

    add_chunk(session, doc, 1, "new passage", owner_id=user.id)
    session.commit()
    new = knowledge_fingerprint(session, user.id, settings)
    assert new != old

    put_cached_answer(session, owner_id=user.id, question="q2", query_vector=vec(1), fingerprint=new,
                      result=AnswerResult("new", grounded=True), settings=settings)
    session.commit()
    # The entry made for the previous knowledge base was removed, not left until the TTL.
    assert session.execute(text("SELECT count(*) FROM semantic_cache_entries")).scalar_one() == 1
    assert get_cached_answer(session, owner_id=user.id, query_vector=vec(0), fingerprint=old, settings=settings) is None
