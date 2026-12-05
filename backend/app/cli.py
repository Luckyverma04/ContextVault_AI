"""Command-line interface for the ContextVault pipeline.

Run from the `backend/` folder:

    python -m app.cli extract      # videos -> audio
    python -m app.cli transcribe   # audio  -> transcripts (jsons/)
    python -m app.cli embed        # transcripts -> searchable index
    python -m app.cli ask "where is the pricing plan explained?"

Uploaded files (TXT, PDF text, DOCX text, CSV, XLSX, MP3/WAV audio, MP4/MOV/MKV/WEBM video) go
through a separate command and share the same index:

    python -m app.cli ingest report.pdf sales.xlsx standup.mp3 some_folder/

With STORAGE_BACKEND=postgres (see docs/DATABASE_SETUP.md) the same `ingest`, `embed` and `ask`
commands use PostgreSQL + pgvector. Two extra commands help with that backend:

    python -m app.cli import-index --dry-run   # preview moving an old index.joblib into PostgreSQL
    python -m app.cli import-index             # ...and do it (idempotent; originals are not touched)
    python -m app.cli db-health                # same as: python -m app.db check
"""
from __future__ import annotations

import argparse
import dataclasses
import getpass
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.ingestion import pipeline as ingest_pipeline
from app.ingestion.manifest import ManifestError
from app.ingestion.models import FileStatus, IngestionError
from app.services import audio, index_store, ollama, transcription, transcripts
from app.services.answering import AnswerResult, answer_question
from app.services.audio import AudioExtractionError
from app.services.ollama import OllamaError
from app.storage import legacy_import
from app.storage.base import StorageNotAvailableError
from app.storage.factory import get_store


def _print_result(result: AnswerResult) -> None:
    print(f"\n{result.answer}\n")
    if result.sources:
        print("Sources:")
        for s in result.sources:
            print(f"  [{s.ref}] {s.title} · {s.location_label}  (match {s.score:.2f})")
    elif result.grounded and result.retrieved:
        print("Most relevant passages (the answer did not cite any):")
        for s in result.retrieved:
            print(f"  [{s.ref}] {s.title} · {s.location_label}  (match {s.score:.2f})")


def cmd_extract(args, settings) -> int:
    done, failed = audio.extract_all(settings.videos_dir, settings.audios_dir)
    print(f"Extracted {len(done)} file(s); {len(failed)} failed.")
    return 1 if failed else 0


def cmd_transcribe(args, settings) -> int:
    written = transcription.transcribe_all(settings, force=args.force)
    print(f"Wrote {len(written)} transcript(s) to {settings.transcripts_dir}")
    return 0


def cmd_embed(args, settings) -> int:
    items = transcripts.load_transcripts(settings.transcripts_dir)
    # `embed` rebuilds the VIDEO part of the index. Documents added with `ingest` are kept.
    # The store checks its existing data first, so a problem shows up before the slow embedding.
    store = get_store(settings)
    try:
        video_chunks, kept = store.replace_video_chunks(
            lambda: index_store.build_index(items, settings, ollama.embed_texts)
        )
        print(f"Indexed {video_chunks} chunks from {len(items)} videos -> {store.location}")
        if kept:
            print(f"Kept {kept} chunk(s) from ingested documents.")
    finally:
        store.close()
    return 0


def cmd_ingest(args, settings) -> int:
    overrides = {}
    if args.chunk_chars is not None:
        overrides["chunk_target_chars"] = args.chunk_chars
    if args.chunk_overlap is not None:
        overrides["chunk_overlap_chars"] = args.chunk_overlap
    settings = dataclasses.replace(settings, **overrides)

    report = ingest_pipeline.ingest_paths(args.paths, settings, ollama.embed_texts)
    for o in report.outcomes:
        detail = f"{o.chunks} chunk(s)" if o.status == FileStatus.INDEXED else o.message
        print(f"  [{o.status.value:9}] {ingest_pipeline.display_name(o.path.name)}  {detail}")
        for w in o.warnings:
            print(f"              warning: {w}")
    print(
        f"Indexed {report.count(FileStatus.INDEXED)} file(s) ({report.total_chunks} chunks); "
        f"{report.count(FileStatus.DUPLICATE)} duplicate, {report.count(FileStatus.SKIPPED)} skipped, "
        f"{report.count(FileStatus.FAILED)} failed."
    )
    return 1 if report.has_failures else 0


def cmd_ask(args, settings) -> int:
    overrides = {}
    if args.top_k is not None:
        overrides["top_k"] = args.top_k
    if args.min_score is not None:
        overrides["min_score"] = args.min_score
    settings = dataclasses.replace(settings, **overrides)

    question = " ".join(args.question).strip() or input("Enter your query: ").strip()
    if not question:
        print("Please enter a question.", file=sys.stderr)
        return 2
    store = get_store(settings)
    try:
        # With PostgreSQL the "index" runs its queries lazily, so the store must stay open until
        # the answer is built; FileStore.close() is a no-op.
        index = store.open_search(args.source)
        _print_result(answer_question(question, index, settings))
    finally:
        store.close()
    return 0


def cmd_import_index(args, settings) -> int:
    """Import a legacy index.joblib + manifest into PostgreSQL (read-only on the legacy files)."""
    index_path = args.index or settings.index_path
    if args.manifest:
        manifest_path = args.manifest
    elif args.index:
        manifest_path = args.index.with_suffix(".manifest.json")
    else:
        manifest_path = settings.manifest_file

    data = legacy_import.load_legacy(index_path, manifest_path)  # validates; never writes
    print(f"Legacy index: {index_path} ({data.records_in_file} chunk(s), {len(data.documents)} document record(s))")

    if settings.storage_backend != "postgres":
        if not args.dry_run:
            raise StorageNotAvailableError(
                "import-index writes to PostgreSQL, but STORAGE_BACKEND is 'file'. Set STORAGE_BACKEND=postgres "
                "and DATABASE_URL (see docs/DATABASE_SETUP.md), then run `python -m app.db init` first."
            )
        report = legacy_import.ImportReport(
            dry_run=True, records_in_file=data.records_in_file, invalid_count=data.invalid_count,
            documents_new=len(data.documents), documents_reconstructed=len(data.reconstructed),
            chunks_new=len(data.chunks), video_chunks_new=data.video_chunks, warnings=list(data.warnings),
        )
        for line in report.summary_lines():
            print(line)
        print("The database was not consulted (STORAGE_BACKEND=file), so 'added' counts are upper bounds.")
        return 0

    store = get_store(settings)
    try:
        print(f"Target: {store.location}")
        report = store.import_legacy_index(data, dry_run=args.dry_run)
    finally:
        store.close()
    for line in report.summary_lines():
        print(line)
    return 0


def cmd_db_health(args, settings) -> int:
    """Alias for `python -m app.db check`."""
    try:
        from app.db.__main__ import main as db_main

        return db_main(["check"])
    except ImportError as exc:
        print(
            "Error: the PostgreSQL packages are not installed "
            f"(pip install -r requirements.txt; missing: {exc.name or exc}).",
            file=sys.stderr,
        )
        return 1


def _auth_service(settings) -> AuthService:
    from app.auth.security import JWTCodec
    from app.auth.service import AuthService

    if not settings.auth_jwt_secret:
        raise ValueError("AUTH_JWT_SECRET must be set before using authentication commands.")
    return AuthService(
        JWTCodec(settings.auth_jwt_secret, ttl_seconds=settings.auth_access_ttl_seconds),
        max_failures=settings.auth_max_login_failures,
        lock_seconds=settings.auth_lock_seconds,
    )


def _user_session(settings):
    from app.db.session import create_db_engine, create_session_factory

    if settings.storage_backend != "postgres":
        raise ValueError("User commands require STORAGE_BACKEND=postgres.")
    engine = create_db_engine(settings)
    return engine, create_session_factory(engine)


def _prompt_password(confirm: bool = False) -> str:
    password = getpass.getpass("Password: ")
    if not password:
        raise ValueError("Password must not be empty.")
    if confirm and password != getpass.getpass("Repeat password: "):
        raise ValueError("Passwords do not match.")
    return password


def cmd_user_create(args, settings) -> int:
    from app.auth.security import PasswordHasher
    from app.db.models import User
    from sqlalchemy.exc import IntegrityError

    _auth_service(settings)  # Validate the signing configuration before changing the DB.
    engine, factory = _user_session(settings)
    try:
        email = args.email.strip().lower()
        if not email or "@" not in email:
            raise ValueError("A valid email address is required.")
        password = _prompt_password(confirm=True)
        user = User(email=email, password_hash=PasswordHasher().hash(password), is_admin=args.admin)
        with factory() as session:
            session.add(user)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                raise ValueError("A user with that email already exists.") from None
            print(f"Created user {user.email} ({user.id}).")
            if user.is_admin:
                print("Granted administrator access.")
    finally:
        engine.dispose()
    return 0


def _find_user(session, email: str) -> User:
    from app.db.models import User
    from sqlalchemy import func, select

    normalized = email.strip().lower()
    user = session.execute(select(User).where(func.lower(User.email) == normalized)).scalar_one_or_none()
    if user is None:
        raise ValueError("User not found.")
    return user


def cmd_user_list(args, settings) -> int:
    from app.db.models import User
    from sqlalchemy import select

    engine, factory = _user_session(settings)
    try:
        with factory() as session:
            users = session.execute(select(User).order_by(User.email)).scalars()
            for user in users:
                state = "active" if user.is_active else "disabled"
                role = "admin" if user.is_admin else "user"
                print(f"{user.id}  {user.email}  {state}  {role}")
    finally:
        engine.dispose()
    return 0


def cmd_user_status(args, settings) -> int:
    from app.auth.service import AuthService

    engine, factory = _user_session(settings)
    try:
        with factory() as session:
            user = _find_user(session, args.email)
            user.is_active = args.enabled
            if not args.enabled:
                AuthService.revoke_all_tokens(user)
            session.commit()
            print(f"{user.email}: {'enabled' if args.enabled else 'disabled'}.")
    finally:
        engine.dispose()
    return 0


def cmd_user_revoke(args, settings) -> int:
    from app.auth.service import AuthService

    engine, factory = _user_session(settings)
    try:
        with factory() as session:
            user = _find_user(session, args.email)
            AuthService.revoke_all_tokens(user)
            session.commit()
            print(f"Revoked all tokens for {user.email}.")
    finally:
        engine.dispose()
    return 0


def cmd_user_admin(args, settings) -> int:
    engine, factory = _user_session(settings)
    try:
        with factory() as session:
            user = _find_user(session, args.email)
            user.is_admin = args.grant
            session.commit()
            print(f"{user.email}: {'administrator' if args.grant else 'regular user'}.")
    finally:
        engine.dispose()
    return 0


def cmd_login(args, settings) -> int:
    auth = _auth_service(settings)
    engine, factory = _user_session(settings)
    try:
        with factory() as session:
            token = auth.authenticate(session, args.email, _prompt_password())
            session.commit()
            if args.show_token:
                print(token)
            else:
                print("Login successful. Access token generated; it was hidden for your safety.")
    finally:
        engine.dispose()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="contextvault", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("extract", help="extract audio from videos").set_defaults(func=cmd_extract)

    p = sub.add_parser("transcribe", help="transcribe audio with Whisper")
    p.add_argument("--force", action="store_true", help="re-transcribe existing files")
    p.set_defaults(func=cmd_transcribe)

    sub.add_parser("embed", help="chunk transcripts and build the search index").set_defaults(func=cmd_embed)

    p = sub.add_parser("ingest", help="add files (documents, CSV/XLSX, audio, video) to the search index")
    p.add_argument("paths", nargs="+", type=Path, help="files or folders to ingest")
    p.add_argument("--chunk-chars", type=int, help="target characters per chunk")
    p.add_argument("--chunk-overlap", type=int, help="overlap characters between chunks")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question", nargs="*", help="your question (prompted if omitted)")
    p.add_argument("--top-k", type=int, help="number of chunks to retrieve")
    p.add_argument("--min-score", type=float, help="minimum cosine similarity (0-1)")
    p.add_argument("--source", help="search only this file (part of its name, e.g. --source resume)")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("import-index", help="import a legacy index.joblib + manifest into PostgreSQL")
    p.add_argument("--index", type=Path, help="legacy index file (default: INDEX_PATH)")
    p.add_argument("--manifest", type=Path, help="legacy manifest (default: next to the index)")
    p.add_argument("--dry-run", action="store_true", help="validate and report only; write nothing")
    p.set_defaults(func=cmd_import_index)

    sub.add_parser("db-health", help="check PostgreSQL connection, pgvector and migrations").set_defaults(
        func=cmd_db_health
    )

    p = sub.add_parser("user-create", help="create a PostgreSQL user interactively")
    p.add_argument("email")
    p.add_argument("--admin", action="store_true", help="grant administrator status")
    p.set_defaults(func=cmd_user_create)

    sub.add_parser("user-list", help="list PostgreSQL users").set_defaults(func=cmd_user_list)

    p = sub.add_parser("user-enable", help="enable a PostgreSQL user")
    p.add_argument("email")
    p.set_defaults(func=lambda args, settings: cmd_user_status(args, settings))
    p.set_defaults(enabled=True)

    p = sub.add_parser("user-disable", help="disable a PostgreSQL user and revoke tokens")
    p.add_argument("email")
    p.set_defaults(func=lambda args, settings: cmd_user_status(args, settings))
    p.set_defaults(enabled=False)

    p = sub.add_parser("user-revoke", help="revoke all access tokens for a user")
    p.add_argument("email")
    p.set_defaults(func=cmd_user_revoke)

    p = sub.add_parser("user-grant-admin", help="grant administrator status to a user")
    p.add_argument("email")
    p.set_defaults(func=cmd_user_admin, grant=True)

    p = sub.add_parser("user-revoke-admin", help="remove administrator status from a user")
    p.add_argument("email")
    p.set_defaults(func=cmd_user_admin, grant=False)

    p = sub.add_parser("login", help="log in interactively and print a JWT access token")
    p.add_argument("email")
    p.add_argument("--show-token", action="store_true", help="print the JWT (avoid sharing it)")
    p.set_defaults(func=cmd_login)
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args, get_settings())
    except (OllamaError, AudioExtractionError, IngestionError, ManifestError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
