"""PostgreSQL + pgvector storage layer (Phase 3).

Nothing here is imported by the default file-based backend, and this package does not import
SQLAlchemy at import time, so `STORAGE_BACKEND=file` users never need the database dependencies.
Import the submodules you need:

    app.db.models    SQLAlchemy models (Document, Chunk, ChunkEmbedding)
    app.db.session   engine / session factory
    app.db.health    connection + schema health checks
    app.db.init_db   pgvector extension + Alembic migration helpers
"""
