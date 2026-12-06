# Phase 6 — Semantic answer cache

Phase 6 adds a PostgreSQL + pgvector cache for completed answers. Entries are scoped to the
authenticated owner. Cross-owner administrator searches bypass caching. A cache hit requires both:

1. the question embedding to be above `SEMANTIC_CACHE_THRESHOLD` cosine similarity; and
2. the visible knowledge-base fingerprint to match.

The fingerprint is built from the owner's document, chunk and embedding row keys and PostgreSQL row
versions (`xmin`), plus the embedding/LLM model names and retrieval settings. It never hashes the
vectors or the text, so it stays cheap on large vaults, and any insert, update or delete changes it.
The Ollama URL is not part of it. A question is answered from the cache only when the fingerprint
matches, so additions, edits and deletions invalidate earlier entries; entries for an older
fingerprint are deleted the next time that owner stores an answer, and all entries expire after
`SEMANTIC_CACHE_TTL_SECONDS`. Cache lookups use an exact (not HNSW) scan so other users' entries can
never hide a valid hit. If the cache itself fails, `/ask` logs a warning and answers without it.
Fingerprinting still reads one key per row for the owner, so measure latency on a representative vault
before enabling the cache broadly.

Migration: `0006_semantic_cache` (down revision `0005_upload_jobs`). Apply it with:

```powershell
python -m app.db init
```

The cache is opt-in. Enable it after validating the migration against an isolated test database:

```text
SEMANTIC_CACHE_ENABLED=true
SEMANTIC_CACHE_THRESHOLD=0.96
SEMANTIC_CACHE_TTL_SECONDS=86400
```

Cache rows contain the question, its embedding, the answer, and citation metadata. Treat this data
with the same access and retention controls as conversation history.
