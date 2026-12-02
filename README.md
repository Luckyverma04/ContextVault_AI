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

**Try it without any videos.** The repository already includes sample transcripts in `jsons/`, so you can run only steps 3 and 4.

**Sources are never made up.** The model only cites numbered excerpts like `[2]`. The video name and timestamps shown under *Sources* are looked up from your index, and citations to excerpts that were not retrieved are removed. If nothing in your data is similar enough to the question, you get a "couldn't find anything" answer and the LLM is not called at all.

**Tuning.** Use `--top-k` and `--min-score` on `ask`, or the matching variables in `.env` (see `.env.example`). The default `MIN_SCORE` is a starting point; tune it on your own content.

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
│   │   ├── cli.py                 # extract / transcribe / embed / ask
│   │   ├── core/                  # config (env-based) and logging
│   │   └── services/
│   │       ├── audio.py           # FFmpeg extraction
│   │       ├── transcription.py   # Whisper (lazy-loaded)
│   │       ├── transcripts.py     # read/write transcript JSON
│   │       ├── chunking.py        # merge segments into overlapping windows
│   │       ├── ollama.py          # embeddings + generation client
│   │       ├── index_store.py     # build / save / load the index
│   │       ├── retrieval.py       # cosine similarity + threshold
│   │       └── answering.py       # grounded prompt + validated sources
│   ├── tests/
│   └── requirements*.txt
├── legacy/                        # original prototype scripts (unchanged)
├── jsons/                         # sample transcripts (one JSON per video)
├── docs/images/
├── .env.example
└── .github/workflows/ci.yml
```

---

## Known limitations

- Single user, local files only, and video content only (more formats and multi-user support are on the roadmap).
- The index is a local `joblib` file, which is fine for a prototype but does not scale. PostgreSQL + pgvector replaces it in Phase 3.
- Whisper and Ollama quality depend on your hardware and models; the `MIN_SCORE` threshold needs tuning on real content.
- It is command-line only for now.

---

## Roadmap

ContextVault is being turned into a multi-user knowledge platform where every user uploads their own files and gets private, searchable knowledge bases.

<p align="center">
  <img src="docs/images/architecture.svg" alt="Planned architecture: React frontend, FastAPI backend, PostgreSQL with pgvector, S3-compatible storage, Redis job queue, background workers and Ollama" width="100%">
</p>

Each phase will land as its own reviewed pull request:

- [x] **Phase 1:** clean up and refactor the existing pipeline, add configuration, tests and docs
- [ ] **Phase 2:** multi-format ingestion (video, audio, PDF, DOCX, TXT, CSV, XLSX)
- [ ] **Phase 3:** PostgreSQL + pgvector storage with migrations
- [ ] **Phase 4:** JWT authentication and strict per-user isolation
- [ ] **Phase 5:** S3-compatible file storage, batch upload and background processing with per-file status
- [ ] **Phase 6:** semantic caching, invalidated whenever a knowledge base changes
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
