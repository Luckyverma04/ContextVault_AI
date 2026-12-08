"""Thin client for the Google Gemini API (REST, via `requests`; no extra dependency).

Errors are raised as `GeminiError`, a subclass of `OllamaError`, so every existing
`except OllamaError` handler in the API and CLI keeps working unchanged.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import dataclasses
import json
import logging
import os
from pathlib import Path
import re
import time

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from app.core.config import Settings
from app.services import model_router
from app.services.ollama import OllamaError
from app.services.prompts import parse_json_response, split_system_prompt

_BASE = "https://generativelanguage.googleapis.com/v1beta"
_EMBED_BATCH_LIMIT = 100  # Cloud batch embedding limit
_ORIG_REQUESTS_POST = requests.post
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRY_MAX_ATTEMPTS = 3
_BACKOFF_BASE_SECONDS = 0.6
MEDIA_CACHE_TTL_SECONDS = 46 * 3600

log = logging.getLogger(__name__)

_SESSION = requests.Session()
_SESSION.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))

_telemetry_sink: ContextVar[Callable[[dict], None] | None] = ContextVar("gemini_telemetry_sink", default=None)
_telemetry_step: ContextVar[str] = ContextVar("gemini_telemetry_step", default="generate")
_single_hit_mode: ContextVar[bool] = ContextVar("gemini_single_hit_mode", default=False)
_media_handle_cache: dict[str, dict[str, object]] = {}


@contextmanager
def single_hit_context(enabled: bool = True):
    """Disable blind retries on 429/503 so pool router handles permission-gated failover."""
    tok = _single_hit_mode.set(enabled)
    try:
        yield
    finally:
        _single_hit_mode.reset(tok)


@contextmanager
def telemetry_context(step: str, sink: Callable[[dict], None] | None = None):
    """Attach step name and optional telemetry sink to Cloud AI calls in the current thread/task."""
    t_step = _telemetry_step.set(step)
    t_sink = _telemetry_sink.set(sink) if sink is not None else None
    try:
        yield
    finally:
        _telemetry_step.reset(t_step)
        if t_sink is not None:
            _telemetry_sink.reset(t_sink)


def _emit_telemetry(entry: dict) -> None:
    sink = _telemetry_sink.get()
    if sink is not None:
        try:
            sink(entry)
        except Exception:
            pass


class GeminiError(OllamaError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_kind: str | None = None,
        cooldown_seconds: int = 60,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.error_kind = error_kind
        self.cooldown_seconds = cooldown_seconds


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
    return GeminiError(
        f"Cloud AI Engine error {code}.{hint}{detail}",
        status_code=code,
        error_kind="quota" if code == 429 else ("overloaded" if code >= 500 else "rejected"),
    )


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


def _extract_model_from_path(path: str) -> str:
    match = re.search(r"/models/([^/:]+):", path)
    return match.group(1) if match else ""


def _post_with_retries(settings: Settings, path: str, payload: dict, *, max_attempts: int = _RETRY_MAX_ATTEMPTS) -> dict:
    last_exc: GeminiError | None = None
    single_hit = _single_hit_mode.get()
    attempts = 1 if single_hit else max(1, max_attempts)
    model_name = _extract_model_from_path(path) or settings.gemini_model
    key4 = (settings.gemini_api_key or "")[-4:]
    current_payload = payload

    for attempt in range(attempts):
        t0 = time.monotonic()
        if model_name:
            model_router.count_request(model_name, key4)
        fake_fault = model_router.check_fake_fault(model_name) if model_name else None
        if fake_fault is not None:
            fault_status, fault_body = fake_fault
            fake_resp = type("FaultResp", (), {"status_code": fault_status, "text": fault_body, "headers": {}, "json": lambda self=None: json.loads(fault_body)})()
            info = model_router.classify_error(fault_status, fault_body)
            last_exc = _explain(fake_resp)
            if info["kind"] == "bad_param" and isinstance(current_payload, dict):
                gen_cfg = current_payload.get("generationConfig")
                if isinstance(gen_cfg, dict) and "thinkingConfig" in gen_cfg:
                    current_payload = {**current_payload, "generationConfig": {k: v for k, v in gen_cfg.items() if k != "thinkingConfig"}}
                    continue
            _emit_telemetry({
                "model_name": model_name, "step": _telemetry_step.get(), "status": "error",
                "duration_ms": int((time.monotonic() - t0) * 1000), "token_count": 0, "error_kind": info["kind"],
            })
            if not single_hit and fault_status == 429 and info["kind"] == "minute" and info["wait_sec"] <= 20 and attempt == 0 and attempts > 1:
                time.sleep(min(2.0, _retry_delay(attempt, fake_resp)))
                continue
            wait_sec = model_router.rest_model(model_name, info, key_last4=key4)
            last_exc.cooldown_seconds = wait_sec
            last_exc.error_kind = str(info["kind"])
            if not single_hit and fault_status in _RETRYABLE_STATUS_CODES and info["kind"] == "overloaded" and attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt, fake_resp))
                continue
            raise last_exc

        try:
            response = _post_fn()(
                f"{_BASE}{path}", headers=_headers(settings), json=current_payload, timeout=settings.request_timeout
            )
        except requests.ConnectionError as exc:
            last_exc = GeminiError("Cannot reach the Cloud AI Engine (network connection error).", status_code=503, error_kind="overloaded")
            if attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt))
                continue
            raise last_exc from exc
        except requests.Timeout as exc:
            last_exc = GeminiError(f"Cloud AI Engine timed out after {settings.request_timeout:.0f}s.", status_code=503, error_kind="overloaded")
            if attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt))
                continue
            raise last_exc from exc

        if response.status_code == 400 and isinstance(current_payload, dict):
            raw_text = getattr(response, "text", "") or ""
            gen_cfg = current_payload.get("generationConfig")
            if "thinking" in raw_text.lower() and isinstance(gen_cfg, dict) and "thinkingConfig" in gen_cfg:
                current_payload = {**current_payload, "generationConfig": {k: v for k, v in gen_cfg.items() if k != "thinkingConfig"}}
                # Schema compatibility strip retries once even in single-hit mode.
                if single_hit:
                    try:
                        retry_resp = _post_fn()(
                            f"{_BASE}{path}", headers=_headers(settings), json=current_payload, timeout=settings.request_timeout
                        )
                        if retry_resp.status_code < 400:
                            response = retry_resp
                        else:
                            raise _explain(retry_resp)
                    except requests.RequestException as exc:
                        raise GeminiError("Cloud AI Engine request failed after parameter strip.", status_code=503) from exc
                else:
                    continue

        if response.status_code in _RETRYABLE_STATUS_CODES:
            raw_text = getattr(response, "text", "") or ""
            info = model_router.classify_error(response.status_code, raw_text)
            last_exc = _explain(response)
            last_exc.error_kind = str(info["kind"])
            _emit_telemetry({
                "model_name": model_name, "step": _telemetry_step.get(), "status": "error",
                "duration_ms": int((time.monotonic() - t0) * 1000), "token_count": 0, "error_kind": info["kind"],
            })
            if info["kind"] == "day" or single_hit:
                wait_sec = model_router.rest_model(model_name, info, key_last4=key4)
                last_exc.cooldown_seconds = wait_sec
                raise last_exc
            if attempt + 1 < attempts:
                time.sleep(_retry_delay(attempt, response))
                continue
            wait_sec = model_router.rest_model(model_name, info, key_last4=key4)
            last_exc.cooldown_seconds = wait_sec
            raise last_exc
        if response.status_code >= 400:
            raw_text = getattr(response, "text", "") or ""
            info = model_router.classify_error(response.status_code, raw_text)
            if info["kind"] == "missing":
                model_router.rest_model(model_name, info, key_last4=key4)
            _emit_telemetry({
                "model_name": model_name, "step": _telemetry_step.get(), "status": "error",
                "duration_ms": int((time.monotonic() - t0) * 1000), "token_count": 0, "error_kind": info["kind"],
            })
            raise _explain(response)
        try:
            body = response.json()
        except ValueError as exc:
            raise GeminiError("Cloud AI Engine returned a response that is not valid JSON.") from exc

        if model_name:
            model_router.clear_model(model_name)
        usage_meta = body.get("usageMetadata") if isinstance(body, dict) else None
        total_tokens = int((usage_meta or {}).get("totalTokenCount") or 0) if isinstance(usage_meta, dict) else 0
        _emit_telemetry({
            "model_name": model_name, "step": _telemetry_step.get(), "status": "ok",
            "duration_ms": int((time.monotonic() - t0) * 1000), "token_count": total_tokens, "error_kind": None,
        })
        return body
    raise last_exc or GeminiError("Cloud AI Engine request failed.")


def _post(settings: Settings, path: str, payload: dict) -> dict:
    return _post_with_retries(settings, path, payload, max_attempts=_RETRY_MAX_ATTEMPTS)


_ORIG_POST_FN = _post


def _model_candidates(settings: Settings) -> list[str]:
    return model_router.model_order(settings)


def _is_retryable_error(exc: GeminiError) -> bool:
    msg = str(exc)
    return is_context_limit(exc) or any(f"error {code}" in msg for code in _RETRYABLE_STATUS_CODES) or "timed out" in msg or "network connection" in msg


def _post_generate_with_fallback(
    settings: Settings,
    build_payload: Callable[[Settings], dict],
) -> tuple[dict, str]:
    custom_post = _post is not _ORIG_POST_FN
    single_hit = _single_hit_mode.get()
    all_models = _model_candidates(settings)
    candidates = all_models if custom_post else model_router.available_models(settings)
    if not candidates:
        raise GeminiError(
            f"All Cloud AI Engine tiers are currently resting after quota/load limits. Next daily reset at {model_router.ist_reset_label()}.",
            status_code=429,
            error_kind="day",
        )
    if single_hit:
        candidates = candidates[:1]
    last_exc: GeminiError | None = None
    for idx, model_name in enumerate(candidates):
        target_settings = settings if model_name == settings.gemini_model else dataclasses.replace(settings, gemini_model=model_name)
        payload = build_payload(target_settings)
        path = f"/models/{model_name}:generateContent"
        try:
            if custom_post or idx == 0:
                data = _post(target_settings, path, payload)
            else:
                data = _post_with_retries(target_settings, path, payload, max_attempts=2)
            return data, model_name
        except GeminiError as exc:
            last_exc = exc
            if idx + 1 < len(candidates) and _is_retryable_error(exc):
                log.warning("Primary Cloud AI tier unavailable (%s); falling back to next Flash tier.", exc)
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


# ---- 46-Hour Cloud Media Upload Reuse Cache ----------------------------------------------------

def get_media_file(file_name: str, settings: Settings) -> dict[str, object] | None:
    """Check whether a previously uploaded Cloud media file is still ACTIVE."""
    if not file_name:
        return None
    fake_state = model_router.check_fake_file_state(file_name)
    if fake_state is not None:
        return None if fake_state == "GONE" else {"name": file_name, "uri": f"fake://{file_name}", "state": fake_state}
    if not settings.gemini_api_key:
        return None
    getter = requests.get if requests.post is not _ORIG_REQUESTS_POST else _SESSION.get
    try:
        resp = getter(f"{_BASE}/{file_name.lstrip('/')}", headers=_headers(settings), timeout=min(20.0, settings.request_timeout))
        return resp.json() if resp.ok else None
    except requests.RequestException:
        return None


def _is_cached_media_reusable(entry: object, size_bytes: int, settings: Settings) -> dict[str, object] | None:
    if not isinstance(entry, dict):
        return None
    file_name = str(entry.get("file_name") or "").strip()
    if not file_name or int(entry.get("size_bytes") or -1) != int(size_bytes):
        return None
    cached_at = float(entry.get("cached_at") or 0)
    if not cached_at or (time.time() - cached_at) > MEDIA_CACHE_TTL_SECONDS:
        return None
    remote = get_media_file(file_name, settings)
    if isinstance(remote, dict) and str(remote.get("state") or "").upper() == "ACTIVE":
        return {
            "file_name": str(remote.get("name") or file_name),
            "file_uri": str(remote.get("uri") or entry.get("file_uri") or ""),
            "size_bytes": int(size_bytes),
            "mime_type": str(entry.get("mime_type") or ""),
            "cached_at": cached_at,
            "reused": True,
        }
    return None


def upload_or_reuse_media(
    file_path: Path,
    display_name: str,
    mime_type: str,
    settings: Settings,
    *,
    cache_key: str | None = None,
    cached_entry: dict[str, object] | None = None,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> dict[str, object]:
    """Upload media via Cloud Files API in 8 MB chunks, or reuse a valid ACTIVE handle (<46h)."""
    size_bytes = file_path.stat().st_size if file_path.exists() else int((cached_entry or {}).get("size_bytes") or 0)
    candidate = cached_entry or (_media_handle_cache.get(cache_key) if cache_key else None)
    reused = _is_cached_media_reusable(candidate, size_bytes, settings)
    if reused is not None:
        return reused

    if os.getenv("FAKE_AI", "").strip() == "1":
        fake_name = f"files/fake-{abs(hash((display_name, size_bytes))) % 100000}"
        result = {
            "file_name": fake_name,
            "file_uri": f"fake://{fake_name}",
            "size_bytes": size_bytes,
            "mime_type": mime_type,
            "cached_at": time.time(),
            "reused": False,
        }
        if cache_key:
            _media_handle_cache[cache_key] = result
        return result

    if size_bytes <= 0:
        raise GeminiError("Media file is empty (0 bytes).")
    headers = _headers(settings)
    start_resp = _post_fn()(
        "https://generativelanguage.googleapis.com/upload/v1beta/files",
        headers={
            **headers,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(size_bytes),
            "X-Goog-Upload-Header-Content-Type": mime_type,
        },
        json={"file": {"display_name": display_name}},
        timeout=settings.request_timeout,
    )
    if start_resp.status_code >= 400:
        raise _explain(start_resp)
    upload_url = start_resp.headers.get("x-goog-upload-url")
    if not upload_url:
        raise GeminiError("Cloud AI Engine did not return a resumable media upload session URL.")

    gran = int(start_resp.headers.get("x-goog-upload-chunk-granularity") or 262144)
    step = max(gran, (max(gran, chunk_bytes) // gran) * gran)
    last_body: dict[str, object] = {}
    with file_path.open("rb") as fh:
        offset = 0
        while offset < size_bytes:
            buf = fh.read(step)
            if not buf:
                break
            is_last = (offset + len(buf)) >= size_bytes
            up_resp = _post_fn()(
                upload_url,
                headers={
                    "Content-Type": mime_type,
                    "X-Goog-Upload-Offset": str(offset),
                    "X-Goog-Upload-Command": "upload, finalize" if is_last else "upload",
                },
                data=buf,
                timeout=settings.request_timeout,
            )
            if up_resp.status_code >= 400:
                raise _explain(up_resp)
            if is_last:
                last_body = up_resp.json()
            offset += len(buf)

    file_obj = last_body.get("file") if isinstance(last_body.get("file"), dict) else last_body
    file_name = str((file_obj or {}).get("name") or "")
    file_uri = str((file_obj or {}).get("uri") or "")
    state = str((file_obj or {}).get("state") or "ACTIVE").upper()
    deadline = time.time() + 180
    while state == "PROCESSING" and time.time() < deadline:
        time.sleep(2.0)
        polled = get_media_file(file_name, settings)
        if not isinstance(polled, dict):
            break
        state = str(polled.get("state") or "").upper()
        file_uri = str(polled.get("uri") or file_uri)
    if state not in {"ACTIVE", ""}:
        raise GeminiError(f"Cloud AI Engine could not finalize uploaded media (state: {state}).")

    entry = {
        "file_name": file_name,
        "file_uri": file_uri,
        "size_bytes": size_bytes,
        "mime_type": mime_type,
        "cached_at": time.time(),
        "reused": False,
    }
    if cache_key:
        _media_handle_cache[cache_key] = entry
    return entry
