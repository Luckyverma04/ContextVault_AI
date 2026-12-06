# Phase 6 — Semantic answer cache

Phase 6 adds a PostgreSQL + pgvector cache for completed answers. Entries are scoped to the
authenticated owner. Cross-owner administrator searches bypass caching. A cache hit requires both:

1. the question embedding to be above `SEMANTIC_CACHE_THRESHOLD` cosine similarity; and
2. the visible knowledge-base fingerprint to match.

The fingerprint covers the owner's document, chunk, and embedding contents and row versions, along
with the model and retrieval settings. In-place edits, additions, and deletions invalidate prior
entries. Entries also expire after `SEMANTIC_CACHE_TTL_SECONDS`. Fingerprinting reads the owner's
indexed content, so measure latency on representative vaults before enabling the cache broadly.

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
