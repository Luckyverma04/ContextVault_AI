"""`python -m app.db check|init` - database health check and initialisation."""
from __future__ import annotations

import argparse
import json
import sys

from app.core.config import get_settings
from app.db.session import redact_database_url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.db", description="ContextVault PostgreSQL utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check the connection, pgvector and migration state (read-only)")
    sub.add_parser("init", help="enable pgvector and apply all migrations (idempotent)")
    args = parser.parse_args(argv)

    from app.db.health import check_database
    from app.db.init_db import DatabaseInitError, init_database
    from app.db.session import DatabaseNotConfiguredError, get_engine

    try:
        settings = get_settings()
        print(f"storage backend: {settings.storage_backend}")
        if not settings.database_url:
            print("DATABASE_URL is not set.", file=sys.stderr)
            return 2
        print(f"database: {redact_database_url(settings.database_url)}")
        engine = get_engine()
        report = check_database(engine) if args.command == "check" else init_database(engine)
    except (DatabaseNotConfiguredError, DatabaseInitError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
