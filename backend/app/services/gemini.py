"""Thin client for the Google Gemini API (REST, via `requests`; no extra dependency).

Errors are raised as `GeminiError`, a subclass of `OllamaError`, so every existing
`except OllamaError` handler in the API and CLI keeps working unchanged.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import logging
import re
import time

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from app.core.config import Settings
from app.services.ollama import OllamaError
from app.services.prompts import parse_json_response, split_system_prompt

_BASE = "https://generativelanguage.googleapis.com/v1beta"
_EMBED_BATCH_LIMIT = 100  # Cloud batch embedding limit
_ORIG_REQUESTS_POST = requests.post
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRY_MAX_ATTEMPTS = 3
_BACKOFF_BASE_SECONDS = 0.6

log = logging.getLogger(__name__)

_SESSION = requests.Session()
_SESSION.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))


class GeminiError(OllamaError):
    pass


def is_context_limit(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(term in message for term in ("context length", "context window", "token limit", "too many tokens", "maximum number of tokens", "max_tokens"))


def _sanitize_cloud_detail(raw: str) -> str:
    text = raw.strip()[:180]
    text = re.sub(r"gemini-[a-z0-9._-]+", "Cloud AI Engine", text, flags=re.IGNORECASE)
    for vendor in ("Google", "google", "Gemini", "gemini", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        text = text.replace(vendor, "Cloud AI Engine" if "KEY" not in vendor else "Cloud AI API key")
    return text


def _post_fn():
    """Respect monkeypatched `requests.post` in tests; use pooled session in production."""
    return requests.post if requests.post is not _ORIG_REQUESTS_POST else _SESSION.post


def _headers(settings: Settings) -> dict[str, str]:
    if not settings.gemini_api_key:
        raise GeminiError("Cloud AI Engine API key is not configured.")
    # The key goes in a header, never in the URL, so it cannot leak into logs or tracebacks.
    return {"x-goog-api-key": settings.gemini_api_key, "Content-Type": "application/json"}


def _explain(response: requests.Response) -> GeminiError:
    code = response.status_code
    detail = ""
    try:
        err = (response.json() or {}).get("error") or {}
        if isinstance(err, dict) and err.get("message"):
            detail = f" ({_sanitize_cloud_detail(str(err['message']))})"
    except ValueError:
        pass
    if code in (400, 403):
        hint = " Check that the Cloud AI API key is valid and active."
    elif code == 404:
        hint = " The configured AI model endpoint was not found."
    elif code == 429:
        hint = " Cloud AI Engine rate limit or quota temporarily reached."
    elif code in (500, 502, 503, 504):
        hint = " Cloud AI Engine is experiencing temporary high demand. Please retry shortly."
    else:
        hint = ""
    return GeminiError(f"Cloud AI Engine error {code}.{hint}{detail}")


def _retry_delay(attempt: int, response: requests.Response | None = None) -> float:
    if response is not None:
        raw_after = response.headers.get("Retry-After") if hasattr(response, "headers") else None
        if raw_after:
            try:
                parsed = float(raw_after)
                if 0 < parsed <= 5.0:
                    return parsed
            except (TypeError, ValueError):
                pass
    return _BACKOFF_BASE_SECONDS * (2**attempt)


def _post_with_retries(settings: Settings, path: str, payload: dict, *, max_attempts: int = _RETRY_MAX_ATTEMPTS) -> dict:
    last_exc: GeminiError | None = None
    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        try:
            response = _post_fn()(
                f"{_BASE}{path}", headers=_headers(settings), json=payload, timeout=settings.request_timeout
            )
        except requests.ConnectionError as exc:
            last_exc = GeminiError("Cannot reach the Cloud AI Engine (network connection error).")
            if attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt))
                continue
            raise last_exc from exc
        except requests.Timeout as exc:
            last_exc = GeminiError(f"Cloud AI Engine timed out after {settings.request_timeout:.0f}s.")
            if attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt))
                continue
            raise last_exc from exc

        if response.status_code in _RETRYABLE_STATUS_CODES:
            last_exc = _explain(response)
            if attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt, response))
                continue
            raise last_exc
        if response.status_code >= 400:
            raise _explain(response)
        try:
            return response.json()
        except ValueError as exc:
            raise GeminiError("Cloud AI Engine returned a response that is not valid JSON.") from exc
    raise last_exc or GeminiError("Cloud AI Engine request failed.")


def _post(settings: Settings, path: str, payload: dict) -> dict:
    return _post_with_retries(settings, path, payload, max_attempts=_RETRY_MAX_ATTEMPTS)


_ORIG_POST_FN = _post


def _model_candidates(settings: Settings) -> list[str]:
    primary = (settings.gemini_model or "").strip() or "gemini-3.8-flash"
    candidates = [primary]
    for fallback in settings.gemini_flash_fallback_chain.split(","):
        fallback = fallback.strip()
        match = re.fullmatch(r"gemini-(\d+)\.(\d+)-flash(?:-lite)?", fallback)
        if not match:
            continue
        version = tuple(map(int, match.groups()))
        if version >= (3, 5) or version == (2, 5):
            continue
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


def _is_retryable_error(exc: GeminiError) -> bool:
    msg = str(exc)
    return is_context_limit(exc) or any(f"error {code}" in msg for code in _RETRYABLE_STATUS_CODES) or "timed out" in msg or "network connection" in msg


def _post_generate_with_fallback(
    settings: Settings,
    build_payload: Callable[[Settings], dict],
) -> tuple[dict, str]:
    candidates = _model_candidates(settings)
    last_exc: GeminiError | None = None
    for idx, model_name in enumerate(candidates):
        target_settings = settings if model_name == settings.gemini_model else dataclasses.replace(settings, gemini_model=model_name)
        payload = build_payload(target_settings)
        path = f"/models/{model_name}:generateContent"
        try:
            if idx == 0 or _post is not _ORIG_POST_FN:
                data = _post(target_settings, path, payload)
            else:
                data = _post_with_retries(target_settings, path, payload, max_attempts=2)
            return data, model_name
        except GeminiError as exc:
            last_exc = exc
            if idx + 1 < len(candidates) and _is_retryable_error(exc):
                log.warning("Primary Cloud AI model unavailable (%s); falling back to secondary Flash model.", exc)
                continue
            raise
    raise last_exc or GeminiError("Cloud AI Engine is temporarily unavailable.")


def _text_of(data: dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason")
        raise GeminiError(f"Cloud AI Engine returned no answer{f' (blocked: {reason})' if reason else ''}.")
    candidate = candidates[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text and candidate.get("finishReason") in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"}:
        raise GeminiError(f"Cloud AI Engine withheld the answer (finishReason: {candidate.get('finishReason')}).")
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
    data, _used_model = _post_generate_with_fallback(settings, lambda s: _body(prompt, s))
    text = _text_of(data).strip()
    if not text:
        raise GeminiError("Cloud AI Engine returned an empty answer.")
    return text


def generate_json(prompt: str, settings: Settings, *, max_output_tokens: int = 8192) -> dict:
    data, _used_model = _post_generate_with_fallback(
        settings,
        lambda s: _body(prompt, s, json_mode=True, max_output_tokens=max_output_tokens),
    )
    text = _text_of(data).strip()
    if not text:
        raise GeminiError("Cloud AI Engine returned an empty JSON response.")
    return parse_json_response(text, "Cloud AI Engine", GeminiError)


def _stream_single_attempt(prompt: str, settings: Settings, model_name: str) -> Iterator[str]:
    target_settings = settings if model_name == settings.gemini_model else dataclasses.replace(settings, gemini_model=model_name)
    url = f"{_BASE}/models/{model_name}:streamGenerateContent?alt=sse"
    with _post_fn()(
        url, headers=_headers(target_settings), json=_body(prompt, target_settings), stream=True, timeout=target_settings.request_timeout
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
            raise GeminiError("Cloud AI Engine returned an empty answer.")


def generate_tokens(prompt: str, settings: Settings) -> Iterator[str]:
    """Yield text from the Cloud AI Engine with 503/429 retry and Flash fallback before first token."""
    candidates = _model_candidates(settings)
    last_exc: GeminiError | None = None
    for idx, model_name in enumerate(candidates):
        attempts = _RETRY_MAX_ATTEMPTS if idx == 0 else 2
        for attempt in range(attempts):
            produced = False
            try:
                for piece in _stream_single_attempt(prompt, settings, model_name):
                    produced = True
                    yield piece
                return
            except GeminiError as exc:
                last_exc = exc
                if produced or not _is_retryable_error(exc):
                    raise
                if attempt + 1 < attempts:
                    time.sleep(_retry_delay(attempt))
                    continue
                break
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_exc = GeminiError("The connection to Cloud AI Engine failed while generating an answer.")
                if produced:
                    raise last_exc from exc
                if attempt + 1 < attempts:
                    time.sleep(_retry_delay(attempt))
                    continue
                if idx + 1 < len(candidates):
                    break
                raise last_exc from exc
    raise last_exc or GeminiError("Cloud AI Engine is experiencing high demand. Please retry shortly.")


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
        raise GeminiError("Cloud AI Engine returned an unexpected number of embeddings.")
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


def test_connectivity(settings: Settings) -> dict[str, object]:
    """Verify that the configured Cloud AI API key reaches the Cloud AI Engine cleanly."""
    headers = _headers(settings)
    getter = requests.get if requests.post is not _ORIG_REQUESTS_POST else _SESSION.get
    try:
        response = getter(f"{_BASE}/models?pageSize=1", headers=headers, timeout=min(15.0, settings.request_timeout))
    except requests.ConnectionError as exc:
        raise GeminiError("Cannot reach the Cloud AI Engine (network connection error).") from exc
    except requests.Timeout as exc:
        raise GeminiError("Cloud AI Engine connectivity check timed out.") from exc
    if response.status_code >= 400:
        raise _explain(response)
    return {"ok": True, "message": "Cloud AI Engine connected and verified."}
