"""Thin, well-behaved client for the local Ollama server."""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import requests
from requests.adapters import HTTPAdapter

from app.core.config import Settings
from app.services.prompts import parse_json_response, split_system_prompt

_ORIG_REQUESTS_POST = requests.post
_SESSION = requests.Session()
_SESSION.mount("http://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
_SESSION.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))


class OllamaError(RuntimeError):
    pass


def _post_fn():
    """Respect monkeypatched `requests.post` in tests; use pooled session in production."""
    return requests.post if requests.post is not _ORIG_REQUESTS_POST else _SESSION.post


def _post(settings: Settings, path: str, payload: dict) -> dict:
    url = f"{settings.ollama_url}{path}"
    try:
        response = _post_fn()(url, json=payload, timeout=settings.request_timeout)
    except requests.ConnectionError as exc:
        raise OllamaError(
            f"Cannot reach Ollama at {settings.ollama_url}. Is `ollama serve` running?"
        ) from exc
    except requests.Timeout as exc:
        raise OllamaError(f"Ollama timed out after {settings.request_timeout:.0f}s ({path}).") from exc
    if response.status_code == 404:
        raise OllamaError(
            f"Ollama returned 404 for {path}. Is the model pulled? "
            f"Try: ollama pull {payload.get('model')}"
        )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise OllamaError(f"Ollama error {response.status_code}: {response.text[:200]}") from exc
    return response.json()


def _embed_batch(batch: list[str], settings: Settings) -> list[list[float]]:
    data = _post(
        settings,
        "/api/embed",
        {"model": settings.embed_model, "input": batch, "truncate": True, "keep_alive": "15m"},
    )
    embeddings = data.get("embeddings")
    if not embeddings or len(embeddings) != len(batch):
        raise OllamaError("Ollama returned an unexpected number of embeddings.")
    return embeddings


def embed_texts(texts: list[str], settings: Settings) -> np.ndarray:
    """Embed `texts` in batches (parallelized when unmocked). Returns an (n, dim) float32 matrix."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    step = max(1, settings.embed_batch_size)
    batches = [texts[offset : offset + step] for offset in range(0, len(texts), step)]
    vectors: list[list[float]] = []
    if len(batches) > 1 and settings.embed_concurrency > 1 and requests.post is _ORIG_REQUESTS_POST:
        workers = min(settings.embed_concurrency, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(lambda b: _embed_batch(b, settings), batches):
                vectors.extend(part)
    else:
        for batch in batches:
            vectors.extend(_embed_batch(batch, settings))
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str, settings: Settings) -> np.ndarray:
    return embed_texts([text], settings)[0]


def _generate_payload(
    prompt: str,
    settings: Settings,
    *,
    stream: bool,
    json_mode: bool = False,
    max_output_tokens: int | None = None,
) -> dict:
    system_text, user_text = split_system_prompt(prompt)
    payload: dict = {
        "model": settings.llm_model,
        "prompt": user_text,
        "stream": stream,
        "keep_alive": "15m",
        "options": {
            "temperature": settings.llm_temperature,
            "num_predict": max_output_tokens or settings.llm_max_output_tokens,
        },
    }
    if json_mode:
        payload["format"] = "json"
    if system_text:
        payload["system"] = system_text
    return payload


def generate(prompt: str, settings: Settings) -> str:
    data = _post(settings, "/api/generate", _generate_payload(prompt, settings, stream=False))
    answer = data.get("response")
    if answer is None:
        raise OllamaError("Ollama returned no 'response' field.")
    return answer.strip()


def generate_json(prompt: str, settings: Settings, *, max_output_tokens: int = 4096) -> dict:
    data = _post(
        settings,
        "/api/generate",
        _generate_payload(prompt, settings, stream=False, json_mode=True, max_output_tokens=max_output_tokens),
    )
    raw = (data.get("response") or "").strip()
    if not raw:
        raise OllamaError("Ollama returned an empty JSON response.")
    return parse_json_response(raw, "Ollama", OllamaError)


def generate_tokens(prompt: str, settings: Settings) -> Iterator[str]:
    """Yield model text until Ollama confirms completion."""
    try:
        with _post_fn()(
            f"{settings.ollama_url}/api/generate",
            json=_generate_payload(prompt, settings, stream=True),
            stream=True, timeout=settings.request_timeout,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line:
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise OllamaError("Ollama could not generate an answer.")
                if event.get("response"):
                    yield event["response"]
                if event.get("done"):
                    return
    except (requests.RequestException, ValueError) as exc:
        raise OllamaError("The connection to Ollama failed while generating an answer.") from exc
    raise OllamaError("Ollama ended the response before completing the answer.")
