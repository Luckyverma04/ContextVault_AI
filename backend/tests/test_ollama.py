import numpy as np
import pytest
import requests

from app.services import ollama
from app.services.ollama import OllamaError


class FakeResponse:
    def __init__(self, json_data=None, status=200, text=""):
        self._json, self.status_code, self.text = json_data, status, text

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def test_embeddings_are_batched(monkeypatch, settings):
    seen = []

    def fake_post(url, json, timeout):
        seen.append(json["input"])
        return FakeResponse({"embeddings": [[1.0, 2.0] for _ in json["input"]]})

    monkeypatch.setattr(requests, "post", fake_post)
    result = ollama.embed_texts(["a", "b", "c", "d", "e"], settings)  # batch size is 2
    assert [len(b) for b in seen] == [2, 2, 1]
    assert result.shape == (5, 2) and result.dtype == np.float32


def test_connection_error_has_actionable_message(monkeypatch, settings):
    def boom(*a, **k):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "post", boom)
    with pytest.raises(OllamaError, match="ollama serve"):
        ollama.embed_texts(["a"], settings)


def test_missing_model_suggests_pull(monkeypatch, settings):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(status=404))
    with pytest.raises(OllamaError, match="ollama pull bge-m3"):
        ollama.embed_texts(["a"], settings)


def test_server_error_is_wrapped(monkeypatch, settings):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(status=500, text="boom"))
    with pytest.raises(OllamaError, match="500"):
        ollama.embed_texts(["a"], settings)


def test_wrong_embedding_count_is_rejected(monkeypatch, settings):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse({"embeddings": [[1.0]]}))
    with pytest.raises(OllamaError, match="unexpected"):
        ollama.embed_texts(["a", "b"], settings)


def test_generate_returns_stripped_text(monkeypatch, settings):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse({"response": "  hi \n"}))
    assert ollama.generate("p", settings) == "hi"


def test_generate_missing_field(monkeypatch, settings):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse({}))
    with pytest.raises(OllamaError):
        ollama.generate("p", settings)
