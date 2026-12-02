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
2. **Whisper** transcribes the audio into timestamped segments.
3. Each segment is saved as a chunk with its video title, number, start time and end time.
4. **BGE-M3** (served by Ollama) turns every chunk into an embedding, and all embeddings are stored in `embeddings.joblib`.

**Querying (every question)**

1. Your question is embedded with the same BGE-M3 model.
2. Cosine similarity finds the 5 most relevant chunks.
3. **Llama 3.2** (served by Ollama) answers using *only* those chunks, naming the video and the start and end timestamps to watch.

---

## Features

- **Timestamped answers:** every answer points to a video and the moment the topic is discussed.
- **Grounded responses:** the prompt restricts the model to the retrieved chunks, tells it not to invent content, and tells it to say so when a question is unrelated or only partly covered.
- **100% local:** Whisper, BGE-M3 and Llama 3.2 all run on your machine through Ollama.
- **Multilingual transcription:** Whisper transcribes spoken Hindi and translates it to English (configurable in `create_chunks.py`).
- **Semantic search:** finds relevant moments by meaning, not just by keyword match.

---

## Tech stack

| Layer | Tools |
|---|---|
| Audio extraction | FFmpeg |
| Speech-to-text | OpenAI Whisper (`medium` model) |
| Embeddings | BGE-M3 via Ollama |
| Answer generation | Llama 3.2 via Ollama |
| Retrieval | pandas, NumPy, scikit-learn (cosine similarity), joblib |
| Language | Python |

---

## Getting started

### Prerequisites

- Python 3.9+
- [FFmpeg](https://ffmpeg.org/download.html) available on your `PATH`
- [Ollama](https://ollama.com/download) installed and running (default `http://localhost:11434`)

### Install

```bash
git clone https://github.com/Luckyverma04/ContextVault_AI.git
cd ContextVault_AI

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install openai-whisper pandas numpy scikit-learn requests joblib
```

### Pull the models

```bash
ollama pull bge-m3
ollama pull llama3.2
```

---

## Usage

Run the scripts in this order:

| Step | Command | What it does |
|---|---|---|
| 1 | `python process_video.py` | Extracts MP3 audio from every file in `videos/` into `audios/` |
| 2 | `python create_chunks.py` | Transcribes each MP3 with Whisper and writes timestamped chunks to `jsons/` |
| 3 | `python read_chunks.py` | Embeds every chunk with BGE-M3 and saves `embeddings.joblib` |
| 4 | `python process_incoming.py` | Asks for your question, retrieves the top 5 chunks, and prints Llama 3.2's answer |

**Before step 1**

- Create the two working folders: `mkdir videos audios`
- Name your videos `video_<number>.<ext>`, for example `video_01.mp4`. The scripts read the number from the filename.

**Try it without any videos**

The repository already includes sample transcripts in `jsons/`. You can skip steps 1 and 2 and run only steps 3 and 4.

**Output files**

`process_incoming.py` also writes the full prompt to `prompt.txt` and the answer to `response.txt`. Both are git-ignored.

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
├── process_video.py       # video -> audio (FFmpeg)
├── create_chunks.py       # audio -> timestamped chunks (Whisper)
├── read_chunks.py         # chunks -> embeddings.joblib (BGE-M3)
├── process_incoming.py    # question -> retrieval -> answer (Llama 3.2)
├── jsons/                 # sample transcripts (one JSON per video)
├── unused/                # early experiments
└── .gitignore
```

The layout will change as the project grows into a full-stack app. See the roadmap below.

---

## Known limitations

These are known and are the first things the roadmap addresses:

- Chunks are raw Whisper segments (a few seconds each), which is often too little context for good retrieval.
- The top 5 chunks are always sent to the model, even when nothing is relevant. There is no similarity threshold yet.
- Model names, the Ollama URL and the Whisper language are hardcoded.
- The scripts run top to bottom with no reusable functions, tests or error handling.
- It is command-line only and supports a single user and video content only.

---

## Roadmap

ContextVault is being turned into a multi-user knowledge platform where every user uploads their own files and gets private, searchable knowledge bases.

<p align="center">
  <img src="docs/images/architecture.svg" alt="Planned architecture: React frontend, FastAPI backend, PostgreSQL with pgvector, S3-compatible storage, Redis job queue, background workers and Ollama" width="100%">
</p>

Each phase will land as its own reviewed pull request:

- [ ] **Phase 1:** clean up and refactor the existing pipeline, add configuration, tests and docs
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
