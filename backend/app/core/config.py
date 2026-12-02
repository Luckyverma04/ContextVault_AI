"""Central configuration. Every setting can be overridden with an environment variable
(or a `.env` file in the repo root); see `.env.example`."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(REPO_ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_path(name: str, default: Path) -> Path:
    return Path(_env(name, str(default))).expanduser()


@dataclass(frozen=True)
class Settings:
    # Ollama
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "bge-m3"
    llm_model: str = "llama3.2"
    request_timeout: float = 120.0
    embed_batch_size: int = 32

    # Whisper (language=None means auto-detect; task is "transcribe" or "translate")
    whisper_model: str = "medium"
    whisper_language: Optional[str] = None
    whisper_task: str = "transcribe"

    # Chunking
    chunk_target_seconds: float = 45.0
    chunk_overlap_seconds: float = 10.0

    # Retrieval
    top_k: int = 5
    min_score: float = 0.35

    # Paths (defaults keep the legacy folder names at the repo root)
    videos_dir: Path = REPO_ROOT / "videos"
    audios_dir: Path = REPO_ROOT / "audios"
    transcripts_dir: Path = REPO_ROOT / "jsons"
    index_path: Path = REPO_ROOT / "index.joblib"


def get_settings() -> Settings:
    """Read settings from the environment (called fresh so tests can override it)."""
    language = os.getenv("WHISPER_LANGUAGE", "").strip() or None
    return Settings(
        ollama_url=_env("OLLAMA_URL", Settings.ollama_url).rstrip("/"),
        embed_model=_env("EMBED_MODEL", Settings.embed_model),
        llm_model=_env("LLM_MODEL", Settings.llm_model),
        request_timeout=float(_env("REQUEST_TIMEOUT", str(Settings.request_timeout))),
        embed_batch_size=int(_env("EMBED_BATCH_SIZE", str(Settings.embed_batch_size))),
        whisper_model=_env("WHISPER_MODEL", Settings.whisper_model),
        whisper_language=language,
        whisper_task=_env("WHISPER_TASK", Settings.whisper_task),
        chunk_target_seconds=float(_env("CHUNK_TARGET_SECONDS", str(Settings.chunk_target_seconds))),
        chunk_overlap_seconds=float(_env("CHUNK_OVERLAP_SECONDS", str(Settings.chunk_overlap_seconds))),
        top_k=int(_env("TOP_K", str(Settings.top_k))),
        min_score=float(_env("MIN_SCORE", str(Settings.min_score))),
        videos_dir=_env_path("VIDEOS_DIR", Settings.videos_dir),
        audios_dir=_env_path("AUDIOS_DIR", Settings.audios_dir),
        transcripts_dir=_env_path("TRANSCRIPTS_DIR", Settings.transcripts_dir),
        index_path=_env_path("INDEX_PATH", Settings.index_path),
    )
