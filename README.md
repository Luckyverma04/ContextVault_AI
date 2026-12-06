<p align="center">
  <img src="docs/images/banner.svg" alt="ContextVault AI" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white">
  <img alt="Ollama" src="https://img.shields.io/badge/Ollama-local%20LLMs-000000">
  <img alt="Status" src="https://img.shields.io/badge/status-prototype%20%E2%86%92%20platform-orange">
</p>

# ContextVault AI

**Your personal AI knowledge search engine.** Ask a question in plain English and ContextVault tells you *which video* explains it and *at what timestamp*, using a fully local Retrieval-Augmented Generation (RAG) pipeline. No API keys, no cloud calls, and your data never leaves your machine.

> **Project status:** the CLI prototype described below works today. It is being evolved into a multi-user platform (see the [Roadmap](#roadmap)).

---

## Table of contents

- [How it works](#how-it-works)
- [Features](#features)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Data format](#data-format)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Upcoming features](#upcoming-features)
- [Author](#author)

---

## How it works

<p align="center">
  <img src="docs/images/pipeline.svg" alt="ContextVault AI pipeline: videos to FFmpeg to Whisper to chunks to BGE-M3 embeddings, then query to cosine similarity to Llama 3.2 to answer" width="100%">
</p>

**Indexing (once per batch of videos)**

1. **FFmpeg** extracts the audio track from each video.
2. **Whisper** transcribes the audio into timestamped segments, saved per video as JSON.
3. Short segments are merged into overlapping ~45 second windows, each keeping its real start and end time.
4. **BGE-M3** (served by Ollama) turns every window into an embedding, and the index is saved locally.

**Querying (every question)**

1. Your question is embedded with the same BGE-M3 model.
2. Cosine similarity finds the 5 most relevant chunks, and anything below a similarity threshold is dropped.
3. **Llama 3.2** (served by Ollama) answers using *only* those chunks. The video name and timestamps to watch are attached from your index, not written by the model.

---

## Features

- **Timestamped answers:** every answer points to a video and the moment the topic is discussed.
- **Grounded responses:** the prompt restricts the model to the retrieved chunks, tells it not to invent content, and tells it to say so when a question is unrelated or only partly covered.
- **100% local:** Whisper, BGE-M3 and Llama 3.2 all run on your machine through Ollama.
- **Multilingual transcription:** Whisper auto-detects the spoken language, and can translate to English (for example Hindi to English) through `.env` settings.
- **Semantic search:** finds relevant moments by meaning, not just by keyword match.

---

## Tech stack

| Layer | Tools |
|---|---|
| Audio extraction | FFmpeg |
| Speech-to-text | OpenAI Whisper (`medium` model) |
| Embeddings | BGE-M3 via Ollama |
| Answer generation | Llama 3.2 via Ollama |
| Retrieval | NumPy (cosine similarity), joblib |
| Language | Python |

---

## Getting started

### Prerequisites

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/download.html) available on your `PATH`
- [Ollama](https://ollama.com/download) installed and running (default `http://localhost:11434`)

### Install

```bash
git clone https://github.com/Luckyverma04/ContextVault_AI.git
cd ContextVault_AI/backend

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt            # enough to embed and search existing transcripts
pip install -r requirements-whisper.txt    # only needed to transcribe your own videos (heavy)
```

Optional: copy `.env.example` to `.env` in the repo root to change models, paths or thresholds.

### Pull the models

```bash
ollama pull bge-m3
ollama pull llama3.2
```

---

## Usage

Run these from the `backend/` folder:

| Step | Command | What it does |
|---|---|---|
| 1 | `python -m app.cli extract` | Extracts 16 kHz mono MP3 audio from every video in `videos/` into `audios/` |
| 2 | `python -m app.cli transcribe` | Transcribes each MP3 with Whisper and writes timestamped transcripts to `jsons/` (existing ones are skipped; add `--force` to redo) |
| 3 | `python -m app.cli embed` | Merges segments into ~45 s windows, embeds them with BGE-M3, and saves `index.joblib` |
| 4 | `python -m app.cli ask "your question"` | Retrieves the best chunks and prints a grounded answer with sources |
| + | `python -m app.cli ingest FILE_OR_FOLDER...` | Adds documents, spreadsheets and uploaded audio/video to the same index; see [Document ingestion](#document-ingestion) |
| + | `python -m app.cli import-index [--dry-run]` | PostgreSQL only: imports an old `index.joblib` + manifest; see [PostgreSQL storage](#postgresql-storage-optional) |
| + | `python -m app.cli db-health` | PostgreSQL only: connection, pgvector and migration check (same as `python -m app.db check`) |

**Try it without any videos.** The repository already includes sample transcripts in `jsons/`, so you can run only steps 3 and 4.

**Sources are never made up.** The model only cites numbered excerpts like `[2]`. The video name and timestamps shown under *Sources* are looked up from your index, and citations to excerpts that were not retrieved are removed. If nothing in your data is similar enough to the question, you get a "couldn't find anything" answer and the LLM is not called at all.

**Tuning.** Use `--top-k` and `--min-score` on `ask`, or the matching variables in `.env` (see `.env.example`). The default `MIN_SCORE` is a starting point; tune it on your own content.

### PostgreSQL storage (optional)

By default everything is stored in `index.joblib` plus a JSON manifest. Set `STORAGE_BACKEND=postgres`
and `DATABASE_URL` and the **same** `ingest`, `embed` and `ask` commands store chunks and embeddings in
PostgreSQL + pgvector instead. Nothing ever falls back silently to files: if the database is
unreachable or not migrated, the command fails with an explanation.

```bash
python -m app.db init                    # once: enable pgvector, apply migrations
python -m app.cli db-health              # check connection / extension / schema
python -m app.cli import-index --dry-run # optional: preview moving an old index.joblib in
python -m app.cli import-index           # ...and import it (idempotent; originals untouched)
python -m app.cli ingest report.pdf      # then use the usual commands
python -m app.cli ask --source report "what changed in Q3?"
```

Full setup, migrations, import, video embedding and troubleshooting: [docs/DATABASE_SETUP.md](docs/DATABASE_SETUP.md).
The PostgreSQL code paths for search, import and `embed` are covered by integration tests that need a
real test database (`TEST_DATABASE_URL`); without one they are skipped.

### Document ingestion

`ingest` adds documents to the same index the video pipeline uses, so one `ask` searches both.

```bash
python -m app.cli ingest report.pdf notes.txt contracts/      # files and/or folders
python -m app.cli ingest handbook.docx --chunk-chars 800 --chunk-overlap 100
```

- **Supported now:** TXT (UTF-8/UTF-16/legacy 8-bit), PDF with a text layer, DOCX (paragraphs, headings, tables), CSV/TSV, XLSX, MP3/WAV audio and MP4/MOV/MKV/WEBM video. Scanned PDFs and images need OCR, which is not enabled yet. PPTX and ZIP arrive in later Phase 2 steps; unsupported files are reported as `skipped`, not silently ignored.
- **Merge, never replace.** Each file gets a random `file_id`; a file with the same name but different content is added alongside the old one. Identical content (SHA-256) is reported as `duplicate` and not indexed twice.
- **Type detection uses file contents**, not the extension, so a PDF renamed to `.txt` is still handled as a PDF (with a warning).
- **Safety limits** (each overridable in `.env`): single file 512 MB (`MAX_FILE_BYTES`), at most 200 files per folder or archive (`MAX_FILES_PER_ROOT`), 2 GB expanded size (`MAX_EXPANDED_BYTES`), 100:1 compression ratio (`MAX_COMPRESSION_RATIO`), nesting depth 3 (`MAX_NESTING_DEPTH`). DOCX files are checked as ZIP containers before they are opened.
- **Search one file only:** `python -m app.cli ask "what projects are listed?" --source resume` searches only files whose name contains `resume` (case-insensitive). Without `--source`, everything in the index is searched.
- **Citations** show the location in the file: `p. 3`, `pp. 3-4`, `¶ 12`, `lines 40-52`, `rows 2–15` (CSV), `Sheet1 · rows 2–15` (XLSX) or `01:05 - 01:50` (audio/video).
- **Chunking** is by characters: `CHUNK_TARGET_CHARS` (default 1200) and `CHUNK_OVERLAP_CHARS` (default 150).
- **Manifest.** Every file's status (`indexed`, `failed`, `skipped`) and error reason is recorded in `index.manifest.json`, next to the index (set `MANIFEST_PATH` to move it).
- **`embed` and documents.** `embed` rebuilds only the video part of the index; documents added with `ingest` are kept. Old `index.joblib` files created before this feature load unchanged.
- **Embedding model changes.** All chunks in one index must come from the same embedding model; ingesting with a different model is rejected with a clear message.

#### Spreadsheets (CSV, XLSX)

```bash
python -m app.cli ingest sales.csv workbook.xlsx
python -m app.cli ask "which region had the highest amount?"   # -> workbook.xlsx · Sheet1 · rows 2–15
```

- **CSV:** UTF-8 (with/without BOM), UTF-16 and legacy Windows encodings (with a warning); comma, semicolon, tab or pipe delimiters are detected automatically. Malformed quoting is parsed leniently with a warning; empty, blank and header-only files are reported as `failed` with the reason.
- **XLSX:** every worksheet is indexed, with its name. Empty, header-only and chart sheets are skipped with a warning; hidden sheets are indexed but flagged. Formula cells use their last calculated value; a workbook that was generated by a script and never opened in Excel has none, so the formula text is indexed instead (with a warning).
- **Chunks keep their context.** Each chunk is a group of rows that repeats the sheet name and column headers (`Row 3: Region: East; Amount: 90`), so a retrieved chunk is understandable on its own. The header may be on any row; a first row of numbers is treated as data and the columns are called `Column 1`, `Column 2`, ...
- **Row numbers match your spreadsheet app** (header = row 1; blank rows still count). `CHUNK_TARGET_CHARS` controls chunk size. Tables are limited to 100,000 rows per file.
- Only `.xlsx`/`.xlsm` are read; legacy `.xls` and password-protected workbooks are reported as `skipped` with advice to re-save.

#### Audio and video uploads

```bash
python -m app.cli ingest standup.mp3 interview.wav demo.mp4 recordings/
```

- **Formats:** MP3, WAV, MP4, MOV, MKV, WEBM. Requires **FFmpeg** on your `PATH` and Whisper (`pip install -r requirements-whisper.txt`); a missing dependency is reported per file as `dependency_missing` with install instructions, and never stops the rest of the batch.
- **Same pipeline as the legacy video commands:** `extract_audio` → Whisper `transcribe_audio` → `merge_segments` (`CHUNK_TARGET_SECONDS` / `CHUNK_OVERLAP_SECONDS`) → embeddings. Citations keep timestamps (`01:05 - 01:50`). The Whisper settings (`WHISPER_MODEL`, `WHISPER_LANGUAGE`, `WHISPER_TASK`) apply here too.
- **Transcript cache.** Transcription is the slowest step, so segments are cached as `cache/transcripts/<sha256-of-the-file>.json` (move it with `TRANSCRIPT_CACHE_DIR`). The same bytes are never transcribed twice: a retry after Ollama was down, a re-ingest after deleting the index, or the same recording under another name all reuse it. A cached transcript is only used if it was made with the same Whisper model, language and task. The cache holds the text of your recordings, so it is git-ignored; delete the folder to clear it.
- **No filename collisions.** Nothing is named after the uploaded file: the intermediate MP3 is a `<sha256>.mp3` in a private temp folder that is deleted afterwards, and the cache is keyed by content. Two different files both called `meeting.mp4` in different folders are indexed separately and cannot overwrite each other.
- **Kept separate from the legacy folders.** Uploaded media never writes into `audios/` or `jsons/`; otherwise `embed` would index the same recording a second time.
- Videos without an audio track, unreadable media and recordings with no speech are reported as `failed` with the reason.

**Original scripts.** The prototype scripts are preserved in `legacy/` (run them from the repo root).

**Tests.**

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest
```

---

## Data format

Each file in `jsons/` holds the transcript for one video:

```json
{
  "chunks": [
    {
      "number": "01",
      "title": "video_01",
      "start": 0.0,
      "end": 5.36,
      "text": "Clip 1. The quick brown fox jumps over the lazy dog near the river bank."
    }
  ],
  "text": "full transcript of the video"
}
```

`start` and `end` are in seconds. They are what lets ContextVault point you to an exact moment in a video.

---

## Project structure

```
ContextVault_AI/
├── backend/
│   ├── app/
│   │   ├── cli.py                 # extract / transcribe / embed / ingest / ask / import-index / db-health
│   │   ├── core/                  # config (env-based), logging, filesystem helpers
│   │   ├── ingestion/             # universal file ingestion (Phase 2)
│   │   │   ├── models.py          # Chunk, FileNode, Locator, ExtractionResult, status/error codes
│   │   │   ├── safety.py          # limits, hashing, path/filename sanitising, ZIP-bomb checks
│   │   │   ├── detect.py          # magic-byte file type detection
│   │   │   ├── manifest.py        # persistent per-file status record
│   │   │   ├── chunker.py         # text chunking with locators
│   │   │   ├── pipeline.py        # detect -> extract -> chunk -> embed -> merge
│   │   │   ├── tabular.py         # CSV/XLSX helpers: header detection, header-preserving row chunks
│   │   │   └── extractors/        # txt, pdf, docx, csv, xlsx, audio/video (registry-based)
│   │   ├── db/                    # PostgreSQL + pgvector models, sessions, health checks, migrations helpers
│   │   ├── storage/               # Store interface; FileStore (default) and PostgresStore
│   │   │   ├── pg_search.py       # pgvector similarity search used by `ask`
│   │   │   └── legacy_import.py   # read/validate an old index.joblib + manifest for import-index
│   │   └── services/
│   │       ├── audio.py           # FFmpeg extraction
│   │       ├── transcription.py   # Whisper (lazy-loaded)
│   │       ├── transcripts.py     # read/write transcript JSON
│   │       ├── chunking.py        # merge segments into overlapping windows
│   │       ├── ollama.py          # embeddings + generation client
│   │       ├── index_store.py     # build / save / load the index
│   │       ├── retrieval.py       # cosine similarity + threshold
│   │       └── answering.py       # grounded prompt + validated sources
│   ├── migrations/                # Alembic (0001_initial)
│   ├── tests/
│   └── requirements*.txt
├── legacy/                        # original prototype scripts (unchanged)
├── jsons/                         # sample transcripts (one JSON per video)
├── docs/                          # DATABASE_SETUP.md, images
├── .env.example
└── .github/workflows/ci.yml
```

---

## Known limitations

- The command-line prototype and the default file backend are single-user. Multi-user accounts need `STORAGE_BACKEND=postgres` and `AUTH_JWT_SECRET`. Video, audio, TXT, PDF-text, DOCX-text, CSV and XLSX are searchable; PPTX, archives and OCR are still to come in Phase 2.
- Chunk locators for documents are approximate at chunk boundaries: the overlap text repeated at the start of a chunk is not reflected in its page or paragraph range.
- Password-protected PDFs are not opened.
- The default index is a local `joblib` file, which is fine for a prototype but does not scale. PostgreSQL + pgvector is available as an opt-in backend (`STORAGE_BACKEND=postgres`); the CI `postgres-tests` job runs the whole suite against a real PostgreSQL + pgvector.
- Whisper and Ollama quality depend on your hardware and models; the `MIN_SCORE` threshold needs tuning on real content.
- There is a FastAPI backend (`uvicorn app.api.main:app`) and a command-line interface, but no web UI yet (Phase 7).

---

## Roadmap

ContextVault is being turned into a multi-user knowledge platform where every user uploads their own files and gets private, searchable knowledge bases.

<p align="center">
  <img src="docs/images/architecture.svg" alt="Planned architecture: React frontend, FastAPI backend, PostgreSQL with pgvector, S3-compatible storage, Redis job queue, background workers and Ollama" width="100%">
</p>

Each phase will land as its own reviewed pull request:

- [x] **Phase 1:** clean up and refactor the existing pipeline, add configuration, tests and docs
- [ ] **Phase 2:** multi-format ingestion (video, audio, PDF, DOCX, TXT, CSV, XLSX). *In progress: 2A (core, TXT, PDF text, DOCX text) and 2B (CSV, XLSX, audio/video uploads) done; 2C archives and PPTX, 2D OCR to follow.*
- [x] **Phase 3:** PostgreSQL + pgvector storage with migrations (schema, storage interface, ingestion, pgvector search/`ask`, `import-index`, PostgreSQL `embed`, CLI, docs and CI). The CI `postgres-tests` job runs the suite against a real PostgreSQL + pgvector.
- [x] **Phase 4:** JWT authentication and strict per-user isolation. Set `AUTH_JWT_SECRET` (see `.env.example`) and create users with `python -m app.cli user-create`.
- [x] **Phase 5:** S3-compatible file storage, batch upload and background processing with per-file status
- [x] **Phase 6:** semantic caching, invalidated whenever a knowledge base changes (opt-in via `SEMANTIC_CACHE_ENABLED`). [Setup and validation](docs/PHASE6_SEMANTIC_CACHE.md).
- [ ] **Phase 7:** React + Tailwind dashboard (upload, processing status, chat, history, settings)
- [ ] **Phase 8:** clickable citations that jump to the video timestamp or PDF page
- [ ] **Phase 9:** Docker, CI and deployment guide

---

## Upcoming features

More features will be announced here as they are planned.

---

## Author

**Lucky** ([@Luckyverma04](https://github.com/Luckyverma04))

If this project is useful to you, consider giving it a star.
