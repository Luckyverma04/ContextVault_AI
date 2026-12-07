"""Thin client for the Google Gemini API (REST, via `requests`; no extra dependency).

Errors are raised as `GeminiError`, a subclass of `OllamaError`, so every existing
`except OllamaError` handler in the API and CLI keeps working unchanged.
"""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from app.core.config import Settings
from app.services.ollama import OllamaError
from app.services.prompts import parse_json_response, split_system_prompt

_BASE = "https://generativelanguage.googleapis.com/v1beta"
_EMBED_BATCH_LIMIT = 100  # Gemini's batchEmbedContents limit
_ORIG_REQUESTS_POST = requests.post

_SESSION = requests.Session()
_SESSION.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))


class GeminiError(OllamaError):
    pass


def _post_fn():
    """Respect monkeypatched `requests.post` in tests; use pooled session in production."""
    return requests.post if requests.post is not _ORIG_REQUESTS_POST else _SESSION.post


def _headers(settings: Settings) -> dict[str, str]:
    if not settings.gemini_api_key:
        raise GeminiError("GEMINI_API_KEY is not set.")
    # The key goes in a header, never in the URL, so it cannot leak into logs or tracebacks.
    return {"x-goog-api-key": settings.gemini_api_key, "Content-Type": "application/json"}


def _explain(response: requests.Response) -> GeminiError:
    code = response.status_code
    detail = ""
    try:
        err = (response.json() or {}).get("error") or {}
        if isinstance(err, dict) and err.get("message"):
            detail = f" ({str(err['message'])[:180]})"
    except ValueError:
        pass
    if code in (400, 403):
        hint = " Check that GEMINI_API_KEY is valid and has access to the model."
    elif code == 404:
        hint = " The model name was not found; check GEMINI_MODEL / GEMINI_EMBED_MODEL."
    elif code == 429:
        hint = " Rate limit or quota reached."
    else:
        hint = ""
    return GeminiError(f"Gemini error {code}.{hint}{detail}")


def _post(settings: Settings, path: str, payload: dict) -> dict:
    try:
        response = _post_fn()(
            f"{_BASE}{path}", headers=_headers(settings), json=payload, timeout=settings.request_timeout
        )
    except requests.ConnectionError as exc:
        raise GeminiError("Cannot reach the Gemini API (no internet connection?).") from exc
    except requests.Timeout as exc:
        raise GeminiError(f"Gemini timed out after {settings.request_timeout:.0f}s.") from exc
    if response.status_code >= 400:
        raise _explain(response)
    try:
        return response.json()
    except ValueError as exc:
        raise GeminiError("Gemini returned a response that is not valid JSON.") from exc


def _text_of(data: dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason")
        raise GeminiError(f"Gemini returned no answer{f' (blocked: {reason})' if reason else ''}.")
    candidate = candidates[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text and candidate.get("finishReason") in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"}:
        raise GeminiError(f"Gemini withheld the answer (finishReason: {candidate.get('finishReason')}).")
    return text


def _generation_config(settings: Settings, *, json_mode: bool = False, max_output_tokens: int | None = None) -> dict:
    model = (settings.gemini_model or "").lower()
    config: dict = {"maxOutputTokens": max_output_tokens or settings.llm_max_output_tokens}
    # Gemini 3.6+ deprecates/ignores temperature/topP; set them only for earlier models.
    if not any(tag in model for tag in ("gemini-3.6", "gemini-3.7", "gemini-3.8", "gemini-4")):
        config["temperature"] = settings.llm_temperature
        config["topP"] = 0.9
    if "gemini-3" in model:
        config["thinkingConfig"] = {"thinkingLevel": "LOW", "includeThoughts": False}
    if json_mode:
        config["responseMimeType"] = "application/json"
    return config


def _body(prompt: str, settings: Settings | None = None, *, json_mode: bool = False, max_output_tokens: int | None = None) -> dict:
    system_text, user_text = split_system_prompt(prompt)
    payload: dict = {"contents": [{"role": "user", "parts": [{"text": user_text}]}]}
    if system_text:
        payload["systemInstruction"] = {"parts": [{"text": system_text}]}
    if settings is not None:
        payload["generationConfig"] = _generation_config(settings, json_mode=json_mode, max_output_tokens=max_output_tokens)
    return payload


def generate(prompt: str, settings: Settings) -> str:
    data = _post(settings, f"/models/{settings.gemini_model}:generateContent", _body(prompt, settings))
    text = _text_of(data).strip()
    if not text:
        raise GeminiError("Gemini returned an empty answer.")
    return text


def generate_json(prompt: str, settings: Settings, *, max_output_tokens: int = 8192) -> dict:
    data = _post(
        settings,
        f"/models/{settings.gemini_model}:generateContent",
        _body(prompt, settings, json_mode=True, max_output_tokens=max_output_tokens),
    )
    text = _text_of(data).strip()
    if not text:
        raise GeminiError("Gemini returned an empty JSON response.")
    return parse_json_response(text, "Gemini", GeminiError)


def generate_tokens(prompt: str, settings: Settings) -> Iterator[str]:
    """Yield text as Gemini streams it (server-sent events)."""
    url = f"{_BASE}/models/{settings.gemini_model}:streamGenerateContent?alt=sse"
    try:
        with _post_fn()(
            url, headers=_headers(settings), json=_body(prompt, settings), stream=True, timeout=settings.request_timeout
        ) as response:
            if response.status_code >= 400:
                raise _explain(response)
            produced = False
            for raw in response.iter_lines(chunk_size=1, decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                payload = raw[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                piece = _text_of(json.loads(payload))
                if piece:
                    produced = True
                    yield piece
            if not produced:
                raise GeminiError("Gemini returned an empty answer.")
    except (requests.RequestException, json.JSONDecodeError) as exc:
        raise GeminiError("The connection to Gemini failed while generating an answer.") from exc


def _embed_batch(batch: list[str], settings: Settings, task_type: str) -> list[list[float]]:
    model = settings.gemini_embed_model
    requests_body = [
        {
            "model": f"models/{model}",
            "content": {"parts": [{"text": t}]},
            "taskType": task_type,
            "outputDimensionality": settings.gemini_embed_dim,
        }
        for t in batch
    ]
    data = _post(settings, f"/models/{model}:batchEmbedContents", {"requests": requests_body})
    embeddings = data.get("embeddings")
    if not embeddings or len(embeddings) != len(batch):
        raise GeminiError("Gemini returned an unexpected number of embeddings.")
    return [e["values"] for e in embeddings]


def embed_texts(texts: list[str], settings: Settings, *, task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Embed `texts`. Returns an (n, settings.gemini_embed_dim) float32 matrix, unit-normalised
    (Gemini only guarantees normalised vectors at its full native size)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    step = max(1, min(settings.embed_batch_size, _EMBED_BATCH_LIMIT))
    batches = [texts[offset : offset + step] for offset in range(0, len(texts), step)]
    vectors: list[list[float]] = []
    if len(batches) > 1 and settings.embed_concurrency > 1 and requests.post is _ORIG_REQUESTS_POST:
        workers = min(settings.embed_concurrency, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(lambda b: _embed_batch(b, settings, task_type), batches):
                vectors.extend(part)
    else:
        for batch in batches:
            vectors.extend(_embed_batch(batch, settings, task_type))
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def embed_query(text: str, settings: Settings) -> np.ndarray:
    return embed_texts([text], settings, task_type="RETRIEVAL_QUERY")[0]
