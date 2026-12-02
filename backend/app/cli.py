"""Command-line interface for the ContextVault pipeline.

Run from the `backend/` folder:

    python -m app.cli extract      # videos -> audio
    python -m app.cli transcribe   # audio  -> transcripts (jsons/)
    python -m app.cli embed        # transcripts -> searchable index
    python -m app.cli ask "where is the pricing plan explained?"

Uploaded files (TXT, PDF text, DOCX text, CSV, XLSX, MP3/WAV audio, MP4/MOV/MKV/WEBM video) go
through a separate command and share the same index:

    python -m app.cli ingest report.pdf sales.xlsx standup.mp3 some_folder/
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
    # They are read first so a problem with the existing index shows up before the slow embedding.
    kept = index_store.ingested_part(index_store.load_index(settings.index_path)) \
        if settings.index_path.is_file() else index_store.empty_index()
    index = index_store.build_index(items, settings, ollama.embed_texts)
    if len(kept):
        index = index_store.append_records(index, kept.records, kept.embeddings)
    index_store.save_index(index, settings.index_path)
    print(f"Indexed {len(index) - len(kept)} chunks from {len(items)} videos -> {settings.index_path}")
    if len(kept):
        print(f"Kept {len(kept)} chunk(s) from ingested documents.")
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
    index = index_store.load_index(settings.index_path)
    if args.source:
        index = index_store.filter_index(index, args.source)
    _print_result(answer_question(question, index, settings))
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
