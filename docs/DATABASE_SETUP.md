# Database setup (PostgreSQL + pgvector on Neon)

ContextVault AI can store documents, chunks and embeddings in PostgreSQL with the
[pgvector](https://github.com/pgvector/pgvector) extension. This is **Phase 3, Part 1: the
foundation only**. The schema, connection management, migrations and health checks exist, but
`embed`, `ingest` and `ask` do **not** use PostgreSQL yet (that is Part 2).

> **The file backend stays the default.** With `STORAGE_BACKEND=file` (or unset) the app behaves
> exactly as before: `index.joblib` plus the JSON manifest. Nothing reads or writes PostgreSQL
> unless you run the database commands below, and `index.joblib` is never imported automatically.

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
# Leave STORAGE_BACKEND=file until Part 2 is merged. Setting it to "postgres" is accepted but
# does not yet change how ingest/embed/ask store data.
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

## 4. Tests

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
python -m pytest tests\test_db_postgres_integration.py tests\test_storage_postgres.py -v -rs
Remove-Item Env:TEST_DATABASE_URL, Env:REQUIRE_PG_TESTS
```

A free local alternative is Docker:

```powershell
docker run --name cv-pg -e POSTGRES_PASSWORD=cvtest -e POSTGRES_DB=contextvault_test -p 5432:5432 -d pgvector/pgvector:pg16
$env:DATABASE_URL = "postgresql://postgres:cvtest@localhost:5432/contextvault_test"
python -m app.db init
```

## Troubleshooting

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

## Security

* `DATABASE_URL` lives only in `.env` (git-ignored) or the environment; no credentials are hard-coded.
* The URL is excluded from `Settings.__repr__`, and the utilities print it with the password masked (`user:***@host`). Health-check errors have the password scrubbed.
* Rotate the Neon role password from the dashboard if a URL is ever pasted somewhere it should not be.
