"""Connection, pgvector and schema health checks. Every stage is tolerant: a failure is recorded
in the report (with the password scrubbed) rather than raised."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

from sqlalchemy import Engine, inspect, text
from sqlalchemy.engine import make_url

from app.core.config import get_settings

EXPECTED_TABLES = ("users", "documents", "chunks", "chunk_embeddings")


@dataclass
class HealthReport:
    connected: bool = False
    server_version: Optional[str] = None
    pgvector_version: Optional[str] = None
    current_revision: Optional[str] = None
    head_revision: Optional[str] = None
    missing_tables: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def pgvector_installed(self) -> bool:
        return self.pgvector_version is not None

    @property
    def schema_up_to_date(self) -> bool:
        return (
            self.current_revision is not None
            and self.current_revision == self.head_revision
            and not self.missing_tables
        )

    @property
    def ok(self) -> bool:
        return self.connected and self.pgvector_installed and self.schema_up_to_date and not self.errors

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            pgvector_installed=self.pgvector_installed, schema_up_to_date=self.schema_up_to_date, ok=self.ok
        )
        return data


def scrub(message: str, url: Optional[str]) -> str:
    """Remove the password (raw and URL-encoded) from an error message."""
    if not url:
        return message
    try:
        password = make_url(url).password
    except Exception:
        return message
    if password:
        from urllib.parse import quote

        for secret in {password, quote(password, safe="")}:
            message = message.replace(secret, "***")
    return message


def _first_line(message: str) -> str:
    return message.strip().splitlines()[0] if message.strip() else "unknown error"


def check_connection(engine: Engine) -> tuple[bool, Optional[str], Optional[str]]:
    """(connected, server_version, error). Runs `SELECT version()`."""
    url = engine.url.render_as_string(hide_password=False)
    try:
        with engine.connect() as conn:
            version = conn.execute(text("SHOW server_version")).scalar_one()
        return True, str(version), None
    except Exception as exc:  # noqa: BLE001 - report any driver/network failure
        return False, None, f"{type(exc).__name__}: {scrub(_first_line(str(exc)), url)}"


def check_database(engine: Optional[Engine] = None, check_schema: bool = True) -> HealthReport:
    """Check connectivity, the pgvector extension and (optionally) the migration state."""
    from alembic.runtime.migration import MigrationContext

    from app.db.init_db import head_revision

    report = HealthReport()
    if engine is None:
        from app.db.session import DatabaseNotConfiguredError, get_engine

        try:
            engine = get_engine()
        except (DatabaseNotConfiguredError, ValueError) as exc:
            report.errors.append(str(exc))
            return report
    url = engine.url.render_as_string(hide_password=False)

    report.connected, report.server_version, error = check_connection(engine)
    if error:
        report.errors.append(error)
        return report

    try:
        with engine.connect() as conn:
            report.pgvector_version = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one_or_none()
            if check_schema:
                report.head_revision = head_revision()
                report.current_revision = MigrationContext.configure(conn).get_current_revision()
                # Look in the schema new tables are created in, not everything visible on search_path.
                schema = conn.execute(text("SELECT current_schema()")).scalar_one()
                present = set(inspect(conn).get_table_names(schema=schema))
                report.missing_tables = [t for t in EXPECTED_TABLES if t not in present]
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"{type(exc).__name__}: {scrub(_first_line(str(exc)), url)}")
    return report


def storage_backend_summary() -> dict:
    """Which backend is selected (never includes the URL)."""
    settings = get_settings()
    return {"storage_backend": settings.storage_backend, "database_configured": bool(settings.database_url)}

