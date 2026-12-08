"""Unified white-labeled OpenAI-compatible HTTP client for Fast Edge, Backup Router, Deep Neural & Audio STT."""
from __future__ import annotations

from collections.abc import Iterator
import json
import logging
import re
import time

import requests
from requests.adapters import HTTPAdapter

from app.services import model_router
from app.services.gemini import GeminiError
from app.services.prompts import parse_json_response, split_system_prompt

log = logging.getLogger(__name__)

_ORIG_REQUESTS_POST = requests.post
_SESSION = requests.Session()
_SESSION.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))

_VENDOR_WORDS = re.compile(
    r"\b(?:groq|openrouter|deepseek|openai/gpt-oss-[a-z0-9._-]+|gpt-oss-[a-z0-9._-]+|openai|gemini|ollama|together|fireworks)\b",
    re.IGNORECASE,
)


def is_local_endpoint(url: str) -> bool:
    return model_router.is_local_endpoint_url(url)


def normalize_v1_base_url(base_url: str) -> str:
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        return "http://localhost:11434/v1"
    low = cleaned.lower()
    if low.endswith("/v1") or low.endswith("/v1beta"):
        return cleaned
    if is_local_endpoint(cleaned) or "ollama.com" in low:
        return f"{cleaned}/v1"
    return cleaned


class CloudProviderError(GeminiError):
    """Error raised by an OpenAI-compatible cloud provider, carrying cooldown metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        error_kind: str = "overloaded",
        cooldown_seconds: int = 60,
        slot_id: str = "",
    ):
        super().__init__(message)
        self.status_code = status_code
        self.error_kind = error_kind
        self.cooldown_seconds = cooldown_seconds
        self.slot_id = slot_id


def _post_fn():
    return requests.post if requests.post is not _ORIG_REQUESTS_POST else _SESSION.post


def _sanitize(text: object, slot_label: str = "Cloud AI Engine") -> str:
    cleaned = str(text or "").strip()[:200]
    cleaned = _VENDOR_WORDS.sub(slot_label, cleaned)
    return cleaned


def _headers(api_key: str, *, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    if extra:
        headers.update(extra)
    return headers


def _messages_for(prompt: str) -> list[dict[str, str]]:
    system_text, user_text = split_system_prompt(prompt)
    msgs: list[dict[str, str]] = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    return msgs


def _explain_error(
    response: requests.Response,
    *,
    slot_id: str,
    slot_label: str,
    key_last4: str = "",
) -> CloudProviderError:
    code = int(getattr(response, "status_code", 0) or 0)
    raw_text = getattr(response, "text", "") or ""
    info = model_router.classify_error(code, raw_text)
    if code in (429, 500, 502, 503, 504):
        wait_sec = model_router.rest_slot(slot_id, info, key_last4=key_last4)
    else:
        wait_sec = int(info.get("wait_sec") or 0)

    if code == 429:
        hint = f"{slot_label} rate limit or quota reached (cooldown ~{wait_sec}s)."
    elif code >= 500 or code == 0:
        hint = f"{slot_label} is temporarily overloaded (cooldown ~{wait_sec}s)."
    elif code in (401, 403):
        hint = f"{slot_label} API key was rejected."
    else:
        hint = f"{slot_label} rejected request ({code})."
    detail = _sanitize(info.get("message") or "", slot_label)
    msg = f"{hint}{f' ({detail})' if detail else ''}"
    return CloudProviderError(
        msg,
        status_code=code if code in (429, 503) else (503 if code >= 500 else 400),
        error_kind=str(info.get("kind") or "overloaded"),
        cooldown_seconds=wait_sec,
        slot_id=slot_id,
    )


def generate(
    prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.15,
    max_output_tokens: int = 2048,
    timeout: float = 90.0,
    json_mode: bool = False,
    slot_id: str = "fast_edge:0",
    slot_label: str = "Fast Edge Engine",
) -> str:
    """Execute one single-hit chat completion against an OpenAI-compatible provider."""
    effective_key = (api_key or "").strip()
    if not effective_key:
        if slot_id.startswith("local_vault") and is_local_endpoint(base_url):
            effective_key = "ollama"
        else:
            raise CloudProviderError(f"{slot_label} API key is not configured.", status_code=400, error_kind="rejected", slot_id=slot_id)

    key4 = effective_key[-4:]
    fake_fault = model_router.check_fake_fault(slot_id) or model_router.check_fake_fault(model)
    if fake_fault is not None:
        fault_status, fault_body = fake_fault
        fake_resp = type("FaultResp", (), {"status_code": fault_status, "text": fault_body, "headers": {}})()
        raise _explain_error(fake_resp, slot_id=slot_id, slot_label=slot_label, key_last4=key4)

    url = f"{normalize_v1_base_url(base_url)}/chat/completions"
    payload: dict[str, object] = {
        "model": model,
        "messages": _messages_for(prompt),
        "temperature": temperature,
        "max_tokens": max_output_tokens,
    }
    if json_mode and "deepseek" not in base_url.lower():
        payload["response_format"] = {"type": "json_object"}

    extra_headers = {"HTTP-Referer": "https://contextvault.local", "X-Title": "ContextVault AI"} if "openrouter" in base_url.lower() else None
    t0 = time.monotonic()
    try:
        resp = _post_fn()(url, headers=_headers(effective_key, extra=extra_headers), json=payload, timeout=timeout)
    except requests.RequestException as exc:
        info = {"kind": "overloaded", "detail": f"{slot_label} unreachable", "wait_sec": 60}
        wait_sec = model_router.rest_slot(slot_id, info, key_last4=key4)
        raise CloudProviderError(
            f"Cannot reach {slot_label} ({int((time.monotonic() - t0) * 1000)}ms).",
            status_code=503,
            error_kind="overloaded",
            cooldown_seconds=wait_sec,
            slot_id=slot_id,
        ) from exc

    if resp.status_code >= 400:
        if resp.status_code == 400 and json_mode and "response_format" in payload:
            # Retry once without response_format if a router model rejects json_object schema.
            payload_no_rf = {k: v for k, v in payload.items() if k != "response_format"}
            resp = _post_fn()(url, headers=_headers(effective_key, extra=extra_headers), json=payload_no_rf, timeout=timeout)
        if resp.status_code >= 400:
            raise _explain_error(resp, slot_id=slot_id, slot_label=slot_label, key_last4=key4)

    try:
        data = resp.json()
    except ValueError as exc:
        raise CloudProviderError(f"{slot_label} returned invalid JSON.", status_code=502, slot_id=slot_id) from exc

    choices = data.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
    if not content:
        raise CloudProviderError(f"{slot_label} returned an empty response.", status_code=502, slot_id=slot_id)
    model_router.clear_slot(slot_id)
    model_router.count_request(slot_id, key4)
    return content


def generate_json(prompt: str, **kwargs) -> dict:
    """Execute one JSON-mode completion and safely parse into a Python dict."""
    kwargs["json_mode"] = True
    slot_label = str(kwargs.get("slot_label") or "Cloud AI Engine")
    raw = generate(prompt, **kwargs)
    return parse_json_response(raw, slot_label, CloudProviderError)


def generate_tokens(prompt: str, **kwargs) -> Iterator[str]:
    """Yield completion text (uses non-streaming completion for reliable permission-failover)."""
    text = generate(prompt, **kwargs)
    if text:
        yield text


def transcribe_audio(
    audio_bytes: bytes,
    filename: str,
    *,
    base_url: str,
    api_key: str,
    model: str = "whisper-large-v3-turbo",
    language: str | None = None,
    timeout: float = 60.0,
    slot_id: str = "fast_edge:0",
    slot_label: str = "Fast Edge Engine",
) -> str:
    """Transcribe candidate audio clip via Fast Edge Whisper-compatible endpoint."""
    if not api_key:
        raise CloudProviderError(f"{slot_label} API key is required for server audio transcription.", status_code=400, slot_id=slot_id)
    url = f"{base_url.rstrip('/')}/audio/transcriptions"
    files = {"file": (filename or "answer.webm", audio_bytes, "audio/webm")}
    data: dict[str, str] = {"model": model}
    if language and language.lower() not in {"auto", "hinglish"}:
        lang_code = "hi" if language.lower() == "hindi" else "en"
        data["language"] = lang_code

    resp = _post_fn()(
        url,
        headers={"Authorization": f"Bearer {api_key.strip()}"},
        files=files,
        data=data,
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise _explain_error(resp, slot_id=slot_id, slot_label=slot_label, key_last4=api_key[-4:])
    try:
        parsed = resp.json()
    except ValueError as exc:
        raise CloudProviderError("Audio transcription engine returned invalid JSON.", status_code=502, slot_id=slot_id) from exc
    return str(parsed.get("text") or "").strip()


def test_key(
    *,
    base_url: str,
    api_key: str,
    model: str,
    slot_id: str = "fast_edge:0",
    slot_label: str = "Fast Edge Engine",
) -> dict[str, object]:
    """Send a minimal 1-token verification check to confirm key validity."""
    text = generate(
        "Reply with the single word OK.",
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=0.0,
        max_output_tokens=8,
        timeout=20.0,
        slot_id=slot_id,
        slot_label=slot_label,
    )
    return {"ok": bool(text), "message": f"{slot_label} connected and verified."}
