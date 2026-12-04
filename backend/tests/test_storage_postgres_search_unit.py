"""Stage 3-5 checks that need the database Python packages but NO running database."""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
pytest.importorskip("alembic")

from sqlalchemy.dialects import postgresql  # noqa: E402

from app.db import models as m  # noqa: E402
from app.db.vectors import EmbeddingDimensionError  # noqa: E402
from app.storage.base import StorageError  # noqa: E402
from app.storage.legacy_import import ImportReport, LegacyData  # noqa: E402
from app.storage.pg_search import search_record, source_condition  # noqa: E402
from app.storage.postgres_store import PostgresStore  # noqa: E402

URL = "postgresql://someuser:s3cr3t-pw@127.0.0.1:1/nodb?sslmode=disable"


@pytest.fixture
def pg_settings(settings):
    return dataclasses.replace(settings, storage_backend="postgres", database_url=URL, db_connect_timeout=2)


def test_unreachable_database_errors_never_leak_the_password(pg_settings, tmp_path):
    store = PostgresStore(pg_settings)
    data = LegacyData(tmp_path / "i", tmp_path / "m", 2, [], [])
    try:
        for call in (
            lambda: store.open_search(),
            lambda: store.open_search("x"),
            lambda: store.replace_video_chunks(lambda: pytest.fail("build must not run")),
            lambda: store.import_legacy_index(data),
        ):
            with pytest.raises(StorageError) as exc:
                call()
            assert "s3cr3t-pw" not in str(exc.value) and "python -m app.db init" in str(exc.value)
    finally:
        store.close()


def test_unit_vectors_helper_rejects_bad_input(pg_settings):
    store = PostgresStore(pg_settings)
    with pytest.raises(EmbeddingDimensionError):
        store._unit_vectors(np.ones((1, 256), dtype=np.float32), 1)
    with pytest.raises(EmbeddingDimensionError):
        store._unit_vectors(np.zeros((1, 1024), dtype=np.float32), 1)
    with pytest.raises(ValueError):
        store._unit_vectors(np.ones((2, 1024), dtype=np.float32), 1)
    ok = store._unit_vectors(np.ones((1, 1024), dtype=np.float32), 1)
    assert abs(float(np.linalg.norm(ok[0])) - 1.0) < 1e-5
    store.close()


def test_source_condition_uses_escaped_ilike_parameters():
    compiled = source_condition("100%_x").compile(dialect=postgresql.dialect())
    assert "ILIKE" in str(compiled).upper()
    values = list(compiled.params.values())
    assert "%100\\%\\_x%" in values and "100\\%\\_x%" in values  # literal %, _ ; contains / prefix


def test_search_record_shapes():
    legacy_row = m.Chunk(id=7, chunk_id=None, title="video_01", number="01", start=0.0, end=5.0, text="t", locator={},
                         chunk_key="legacy:abc")
    assert search_record(legacy_row) == {"chunk_id": 7, "title": "video_01", "number": "01", "start": 0.0, "end": 5.0, "text": "t"}
    doc_row = m.Chunk(id=8, chunk_id=0, file_id="f" * 32, root_file_id="f" * 32, chunk_key="f:0", title="a.pdf", number="a.pdf",
                      start=0.0, end=0.0, text="t", source_type="pdf", locator={"page_start": 3})
    rec = search_record(doc_row)
    assert rec["chunk_id"] == 0 and rec["file_id"] == "f" * 32 and rec["locator"] == {"page_start": 3}


def test_import_report_defaults():
    assert ImportReport(dry_run=True).chunks_new == 0
