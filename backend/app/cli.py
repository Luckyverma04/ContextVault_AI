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
