# Database setup (PostgreSQL + pgvector on Neon)

ContextVault AI can store documents, chunks and embeddings in PostgreSQL with the
[pgvector](https://github.com/pgvector/pgvector) extension. With `STORAGE_BACKEND=postgres` the
`ingest`, `embed` and `ask` commands use it, and `import-index` moves an existing `index.joblib` into it.

> **The file backend stays the default.** With `STORAGE_BACKEND=file` (or unset) the app behaves
> exactly as before: `index.joblib` plus the JSON manifest. Nothing reads or writes PostgreSQL
> unless you select it, and `index.joblib` is never imported automatically.
>
> **Status.** The PostgreSQL search (`ask`), `import-index` and `embed` paths have automated tests,
> but those tests need a real PostgreSQL + pgvector database and had **not been run** when this was
> written. Run them against your Neon *test* branch (section 6) before relying on these paths with real data.

## What gets created

| Table | Purpose |
|---|---|
| `documents` | One row per file (mirrors the manifest's `FileNode`): ids, type, size, SHA-256, status, JSONB `warnings` / `metadata`. |
| `chunks` | One row per chunk with the existing record fields (`chunk_id`, `title`, `number`, `start`, `end`, `text`, `chunk_key`, `file_id`, `root_file_id`, `source_type`, JSONB `locator`), JSONB `metadata`, and a generated `text_search` tsvector. |
| `chunk_embeddings` | One `vector(1024)` row per chunk (bge-m3), with the model name. |

Indexes: unique `chunk_key`; B-tree on `file_id`, `root_file_id`, `source_type`, `sha256`, `status`;
GIN on `text_search` (full-text, `simple` configuration so mixed-language text is not stemmed) and on
the JSONB `locator` / `metadata`; **HNSW** on the embedding with `vector_cosine_ops`
(`m = 16`, `ef_construction = 64`), matching the cosine similarity the file backend ranks by.

Embeddings must be exactly **1024 dimensions**. The Python layer and the database both reject
anything else. The 256-dimension fake embeddings used by the existing tests only ever touch the
file backend.

## 1. Create a Neon database

1. Sign in at <https://console.neon.tech> and create a **project** (pick the region closest to you; Postgres 16 or newer).
2. Neon's default database is `neondb` and the default role is the project owner. That role may run `CREATE EXTENSION vector`.
3. Open **Dashboard → Connect** and copy the connection string. Neon offers two hosts:
   * **Direct** (`ep-xxxx.region.aws.neon.tech`): use this for **migrations** and `python -m app.db init`.
   * **Pooled** (`ep-xxxx-pooler.region.aws.neon.tech`, PgBouncer): fine for the running app. ContextVault disables server-side prepared statements, which is what PgBouncer needs.
4. Keep `?sslmode=require` on the URL.

pgvector is enabled by the first migration (`CREATE EXTENSION IF NOT EXISTS vector`). If your role
is not allowed to, run `CREATE EXTENSION vector;` once in the Neon **SQL Editor** and re-run the migration.

## 2. Configure the app (Windows PowerShell)

```powershell
cd path\to\ContextVault_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd backend
pip install -r requirements-dev.txt

cd ..
Copy-Item .env.example .env        # .env is git-ignored; never commit it
notepad .env
```

In `.env` set:

```ini
DATABASE_URL=postgresql://USER:PASSWORD@ep-xxxx.region.aws.neon.tech/neondb?sslmode=require
# "file" (default) or "postgres". With "postgres", ingest / embed / ask / import-index use the database.
STORAGE_BACKEND=file
```

`postgresql://` and `postgres://` URLs are accepted; the psycopg 3 driver is selected automatically.
If the password contains special characters (`@ / : # %`), URL-encode them (for example `@` → `%40`).

Pool settings (all optional, defaults shown in `.env.example`): `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`,
`DB_POOL_TIMEOUT`, `DB_CONNECT_TIMEOUT`, `DB_POOL_RECYCLE`, `DB_POOL_PRE_PING`, `DB_ECHO`.
`DB_POOL_PRE_PING=true` matters on Neon because idle compute is suspended and open connections get dropped.

## 3. Check, migrate, check again

Run these from the `backend` folder with the virtual environment active.

```powershell
cd backend

# Read-only: connection, pgvector, migration state. Exits 0 only if everything is healthy.
python -m app.db check

# Enable pgvector + apply all migrations (idempotent, safe to repeat)
python -m app.db init
# ...or, equivalently, with Alembic directly:
alembic upgrade head

python -m app.db check          # expect "ok": true
alembic current                 # expect 0001_initial (head)
alembic check                   # expect "No new upgrade operations detected."
```

Preview the SQL without touching any database:

```powershell
alembic upgrade head --sql
```

Roll back (drops the three tables; the `vector` extension is left installed because other schemas may use it):

```powershell
alembic downgrade base
```

### Creating future migrations

```powershell
alembic revision --autogenerate -m "describe the change"
# review the generated file in backend\migrations\versions\ before applying it
alembic upgrade head
```

## 4. Using PostgreSQL storage

Set `STORAGE_BACKEND=postgres` (and `DATABASE_URL`) in `.env` or the shell, run `python -m app.db init`
once, then use the normal commands from the `backend` folder. Selecting `postgres` never falls back to
files: an unreachable or un-migrated database stops the command with an explanation
(`PostgreSQL storage is not ready (...). Run: python -m app.db init`).

| Command | On PostgreSQL |
|---|---|
| `python -m app.cli ingest FILE...` | One transaction per file: its `documents` row, every chunk and every embedding, or nothing. Identical content (SHA-256) is detected as a duplicate. Failed/skipped files are recorded. |
| `python -m app.cli ask "question"` | pgvector cosine search (`top_k`, `min_score` as before) feeding the unchanged answering pipeline. `--source TEXT` restricts to files whose name contains `TEXT` (case-insensitive, `%` and `_` are literal) or whose `file_id` starts with it. |
| `python -m app.cli embed` | Rebuilds only the **legacy video** chunks (rows without a `file_id`). Ingested documents, and uploaded audio/video, are kept. |
| `python -m app.cli import-index` | Imports an old `index.joblib` + manifest (section 5). |
| `python -m app.cli db-health` | Same as `python -m app.db check`. |

Rules that apply to every PostgreSQL write:

* Embeddings must be exactly 1024-d (bge-m3), finite and not all zeros, and are stored unit-length.
* The embedding model name is stored with each vector. If any stored vector came from a different
  `EMBED_MODEL`, search, ingest, import and `embed` refuse to run instead of mixing vector spaces.
* `embed` checks the database **before** the slow embedding starts, then swaps the video chunks in one transaction:
  if Ollama fails, a vector has the wrong size, or the database rejects a row, the previous video chunks stay exactly as they were.
* Error messages contain at most the first line of the driver error with the password removed; the URL is
  only ever printed as `user:***@host`.

`ask` with `--source` runs an exact scan of the matching chunks (the approximate HNSW index is bypassed for
that query) so a filter can never silently return fewer than `--top-k` results. Unfiltered queries use the HNSW index.

## 5. Importing an existing index.joblib

`import-index` copies the chunks and embeddings of a legacy file index into PostgreSQL. It only **reads**
the legacy files; they are never modified, moved or deleted.

```powershell
cd backend
# 1. Preview. Validates the files and (with STORAGE_BACKEND=postgres) compares with the database. Writes nothing.
python -m app.cli import-index --dry-run
# 2. Import (needs STORAGE_BACKEND=postgres and a migrated database). One transaction: all or nothing.
python -m app.cli import-index
# Non-default locations:
python -m app.cli import-index --index D:\data\index.joblib --manifest D:\data\index.manifest.json
```

* **Idempotent.** Documents are matched by `file_id`, chunks by `chunk_key`. Running it again adds nothing.
  Legacy video chunks (which have no key) get a content-derived key (`legacy:<hash>`), which `embed` on PostgreSQL also uses, so import and `embed` never duplicate each other.
* **Duplicates.** An indexed file whose SHA-256 is already indexed under a different `file_id` is skipped, with its chunks.
* **Preserved.** Titles, numbers, start/end times, text, locators, `chunk_id`, `file_id`, `root_file_id`, source types, and the manifest's per-file record (name, path, size, SHA-256, status, warnings, errors, timestamps).
* **Validated.** Aborts with nothing written if the index is unreadable/corrupt, newer than this version, empty, has mismatched record/embedding counts, or is not 1024-d. Individual bad chunks (no title or text, NaN or all-zero vector, repeated key) are skipped and counted. A corrupt manifest aborts the import; a missing manifest is allowed (documents are then rebuilt from the chunks, without a content hash).
* **Model identity.** Legacy files do not record which model made their vectors. The import checks the vector size (1024) and stores the configured `EMBED_MODEL` name with them. Importing an index that was built with a *different* 1024-d model cannot be detected: only import indexes you built with the model you have configured.
* `index.joblib` is read with `joblib.load`, which unpickles data. Only import files you created yourself.

Exit code is `0` when the import (or dry run) completed, including when some chunks were skipped (see the printed summary); `1` on any error.

## 6. Tests

```powershell
cd backend
python -m pytest -q             # unit tests; PostgreSQL integration tests are skipped
```

The integration tests need a real PostgreSQL with pgvector and are skipped unless
`TEST_DATABASE_URL` is set. They create and drop a throw-away schema (`cv_test_...`), but use a
**dedicated test database or Neon branch**, never production. Use the branch's **direct** connection
string (Neon > Connect, "Connection pooling" switched off, host without `-pooler`): schema isolation
needs a per-connection `search_path`, which Neon's PgBouncer pooler cannot guarantee (and it rejects
`search_path` as a startup option). The test helpers refuse a `-pooler` host, and refuse a URL that points
at the same database as `DATABASE_URL`.

```powershell
$sec = Read-Host "Neon TEST branch DIRECT url" -AsSecureString
$env:TEST_DATABASE_URL = [System.Net.NetworkCredential]::new("", $sec).Password
$env:REQUIRE_PG_TESTS = "1"      # a missing URL becomes an error instead of a silent skip
python -m pytest tests\test_db_postgres_integration.py tests\test_storage_postgres.py `
    tests\test_storage_postgres_search.py tests\test_storage_postgres_import.py tests\test_storage_postgres_embed.py -v -rs
Remove-Item Env:TEST_DATABASE_URL, Env:REQUIRE_PG_TESTS
```

A free local alternative is Docker (use a throw-away password; the container is for testing only):

```powershell
docker run --name cv-pg -e POSTGRES_PASSWORD=cvtest -e POSTGRES_DB=contextvault_test -p 5432:5432 -d pgvector/pgvector:pg16
$env:TEST_DATABASE_URL = "postgresql://postgres:cvtest@localhost:5432/contextvault_test"
$env:REQUIRE_PG_TESTS = "1"
python -m pytest -q
```

GitHub Actions runs the whole suite twice: once without a database (PostgreSQL tests skipped) and once
against a `pgvector/pgvector:pg16` service container with `REQUIRE_PG_TESTS=1`, so a missing database fails the job instead of skipping.

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `DATABASE_URL is not set` | Create `.env` from `.env.example`, or set `$env:DATABASE_URL`. |
| `STORAGE_BACKEND=postgres requires DATABASE_URL` | You set the backend without a URL. Set both, or set `STORAGE_BACKEND=file`. |
| `Could not enable the pgvector extension ... permission denied` | Run `CREATE EXTENSION vector;` in the Neon SQL Editor, then `alembic upgrade head`. |
| `connection refused` / timeout on first request | Neon compute was suspended; retry (cold start takes a moment) or raise `DB_CONNECT_TIMEOUT`. |
| `password authentication failed` | Re-copy the string from the Neon dashboard; URL-encode special characters. |
| Integration tests all `skipped` | `TEST_DATABASE_URL` is not set in *this* PowerShell session (env vars do not survive a new window or `Remove-Item Env:`). Run with `-rs` to see the reason; set `REQUIRE_PG_TESTS=1` to make it an error. |
| `TEST_DATABASE_URL points at Neon's pooled endpoint` | Use the direct connection string of the test branch (no `-pooler` in the host). |
| Prepared-statement errors behind a pooler | Already handled (`prepare_threshold=None`); make sure you are on the current code. |
| `expected 1024 dimensions` | The embedding model is not bge-m3. Embeddings in PostgreSQL must be 1024-d. |
| `PostgreSQL storage is not ready (...). Run: python -m app.db init` | The database is unreachable, pgvector is missing, or migrations are not applied. `python -m app.cli db-health` shows which. |
| `The PostgreSQL database has no indexed chunks yet` | `ask` on an empty database. Run `ingest`, `embed` or `import-index` first. |
| `No indexed file matches 'X'. Available: ...` | `--source` matched nothing. It matches part of a file name, or the start of a `file_id`. |
| `This database holds embeddings from model 'A' but EMBED_MODEL is 'B'` | Mixed models are refused. Set `EMBED_MODEL` back, or use a fresh database/branch and re-ingest with the new model. |
| `import-index writes to PostgreSQL, but STORAGE_BACKEND is 'file'` | Set `STORAGE_BACKEND=postgres` and `DATABASE_URL`. `--dry-run` works without it. |
| `... could not be read (...)` from `import-index` | The legacy `index.joblib` is truncated or corrupt. It was not modified; restore it from a backup or rebuild it with `embed`. |
| `holds 256-dimensional embeddings` | That index was built with a different model. Rebuild with `EMBED_MODEL=bge-m3` instead of importing. |
| `STORAGE_BACKEND=postgres needs the database packages` | `pip install -r requirements.txt` (sqlalchemy, alembic, psycopg, pgvector). |

## Security

* `DATABASE_URL` lives only in `.env` (git-ignored) or the environment; no credentials are hard-coded.
* The URL is excluded from `Settings.__repr__`, and the utilities print it with the password masked (`user:***@host`). Health-check errors have the password scrubbed.
* Rotate the Neon role password from the dashboard if a URL is ever pasted somewhere it should not be.
