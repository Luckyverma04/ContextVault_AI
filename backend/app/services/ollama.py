"""Thin, well-behaved client for the local Ollama server."""
from __future__ import annotations

from collections.abc import Iterator
import json
import numpy as np
import requests

from app.core.config import Settings


class OllamaError(RuntimeError):
    pass


def _post(settings: Settings, path: str, payload: dict) -> dict:
    url = f"{settings.ollama_url}{path}"
    try:
        response = requests.post(url, json=payload, timeout=settings.request_timeout)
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


def embed_texts(texts: list[str], settings: Settings) -> np.ndarray:
    """Embed `texts` in batches. Returns an (n, dim) float32 matrix."""
    vectors: list[list[float]] = []
    for offset in range(0, len(texts), settings.embed_batch_size):
        batch = texts[offset : offset + settings.embed_batch_size]
        data = _post(settings, "/api/embed", {"model": settings.embed_model, "input": batch})
        embeddings = data.get("embeddings")
        if not embeddings or len(embeddings) != len(batch):
            raise OllamaError("Ollama returned an unexpected number of embeddings.")
        vectors.extend(embeddings)
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str, settings: Settings) -> np.ndarray:
    return embed_texts([text], settings)[0]


def generate(prompt: str, settings: Settings) -> str:
    data = _post(
        settings,
        "/api/generate",
        {"model": settings.llm_model, "prompt": prompt, "stream": False},
    )
    answer = data.get("response")
    if answer is None:
        raise OllamaError("Ollama returned no 'response' field.")
    return answer.strip()


def generate_tokens(prompt: str, settings: Settings) -> Iterator[str]:
    """Yield model text until Ollama confirms completion."""
    try:
        with requests.post(
            f"{settings.ollama_url}/api/generate",
            json={"model": settings.llm_model, "prompt": prompt, "stream": True},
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
