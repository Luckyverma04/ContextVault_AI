"""Provider router: Gemini when an API key is available, otherwise (or on failure) Ollama.

Text generation
    LLM_PROVIDER=auto (default)  Gemini if GEMINI_API_KEY is set, and if Gemini fails (quota, network,
                                 bad key...) the request transparently falls back to Ollama.
    LLM_PROVIDER=gemini          Gemini only, no fallback.
    LLM_PROVIDER=ollama          Ollama only.

Embeddings
    Vectors from different models live in different spaces and cannot be compared, so embeddings
    NEVER fall back per request. The provider is fixed by EMBED_PROVIDER (default `ollama`, so existing
    indexes keep working). `auto` picks Gemini only if the key is set at startup.

Functions look the provider modules up at call time so tests can monkeypatch them.
"""
from __future__ import annotations

from collections.abc import Iterator
import logging
import re

import numpy as np

from app.core.config import Settings
from app.services import gemini, ollama
from app.services.gemini import GeminiError

log = logging.getLogger(__name__)

_VENDOR_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bGEMINI_API_KEY\b|\bGOOGLE_API_KEY\b"), "Cloud AI API key"),
    (re.compile(r"\bgemini-[a-z0-9._-]+\b", re.IGNORECASE), "Cloud AI Engine"),
    (re.compile(r"\bGoogle\s+Gemini\b|\bGemini\b", re.IGNORECASE), "Cloud AI Engine"),
    (re.compile(r"\bOllama\b", re.IGNORECASE), "Local Offline Engine"),
    (re.compile(r"`?ollama\s+serve`?", re.IGNORECASE), "the local inference server"),
    (re.compile(r"`?ollama\s+pull\s+[A-Za-z0-9.:_-]+`?", re.IGNORECASE), "pulling the configured local model"),
]


def normalize_mode_alias(mode: str | None) -> str | None:
    """Normalize white-label mode aliases ('cloud'/'local') to internal provider mode tokens."""
    if mode is None:
        return None
    cleaned = mode.strip().lower()
    if cleaned == "cloud":
        return "gemini"
    if cleaned == "local":
        return "ollama"
    if cleaned in {"auto", "gemini", "ollama"}:
        return cleaned
    return None


def sanitize_error_message(message: object) -> str:
    """Strip external AI vendor names before surfacing errors to API clients."""
    text = str(message or "").strip() or "AI service temporarily unavailable."
    for pattern, replacement in _VENDOR_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def uses_gemini_for_generation(settings: Settings) -> bool:
    return settings.llm_provider not in ("ollama", "local") and bool(settings.gemini_api_key)


def _fallback_allowed(settings: Settings) -> bool:
    return settings.llm_provider == "auto"


def generate(prompt: str, settings: Settings) -> str:
    if uses_gemini_for_generation(settings):
        try:
            return gemini.generate(prompt, settings)
        except GeminiError as exc:
            if not _fallback_allowed(settings):
                raise
            log.warning("Gemini failed (%s); falling back to Ollama.", exc)
    return ollama.generate(prompt, settings)


def generate_json(prompt: str, settings: Settings, *, max_output_tokens: int = 8192) -> dict:
    if uses_gemini_for_generation(settings):
        try:
            return gemini.generate_json(prompt, settings, max_output_tokens=max_output_tokens)
        except GeminiError as exc:
            if not _fallback_allowed(settings):
                raise
            log.warning("Gemini JSON generation failed (%s); falling back to Ollama.", exc)
    return ollama.generate_json(prompt, settings, max_output_tokens=min(max_output_tokens, 6144))


def generate_tokens(prompt: str, settings: Settings) -> Iterator[str]:
    if uses_gemini_for_generation(settings):
        started = False
        try:
            for token in gemini.generate_tokens(prompt, settings):
                started = True
                yield token
            return
        except GeminiError as exc:
            # Once text has been sent to the client we cannot take it back, so only fall back
            # when Gemini failed before producing anything.
            if started or not _fallback_allowed(settings):
                raise
            log.warning("Gemini failed (%s); falling back to Ollama.", exc)
    yield from ollama.generate_tokens(prompt, settings)


def embed_texts(texts: list[str], settings: Settings) -> np.ndarray:
    if settings.embed_provider == "gemini":
        return gemini.embed_texts(texts, settings)
    return ollama.embed_texts(texts, settings)


def embed_query(text: str, settings: Settings) -> np.ndarray:
    if settings.embed_provider == "gemini":
        return gemini.embed_query(text, settings)
    return ollama.embed_query(text, settings)
