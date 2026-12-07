import numpy as np
import pytest

from app.core.config import Settings, get_settings
from app.services import gemini, llm, ollama
from app.services.gemini import GeminiError


def cfg(**kw):
    return Settings(**kw)


def test_no_key_uses_ollama(monkeypatch):
    monkeypatch.setattr(ollama, "generate", lambda p, s: "from-ollama")
    monkeypatch.setattr(gemini, "generate", lambda p, s: pytest.fail("gemini must not be called"))
    assert llm.generate("q", cfg()) == "from-ollama"


def test_key_uses_gemini(monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda p, s: "from-gemini")
    monkeypatch.setattr(ollama, "generate", lambda p, s: pytest.fail("ollama must not be called"))
    assert llm.generate("q", cfg(gemini_api_key="k")) == "from-gemini"


def test_gemini_failure_falls_back_in_auto_mode(monkeypatch):
    def boom(p, s):
        raise GeminiError("quota")
    monkeypatch.setattr(gemini, "generate", boom)
    monkeypatch.setattr(ollama, "generate", lambda p, s: "from-ollama")
    assert llm.generate("q", cfg(gemini_api_key="k")) == "from-ollama"


def test_gemini_only_mode_does_not_fall_back(monkeypatch):
    def boom(p, s):
        raise GeminiError("quota")
    monkeypatch.setattr(gemini, "generate", boom)
    with pytest.raises(GeminiError):
        llm.generate("q", cfg(gemini_api_key="k", llm_provider="gemini"))


def test_stream_falls_back_only_before_first_token(monkeypatch):
    def early(p, s):
        raise GeminiError("x")
        yield
    monkeypatch.setattr(gemini, "generate_tokens", early)
    monkeypatch.setattr(ollama, "generate_tokens", lambda p, s: iter(["a", "b"]))
    assert list(llm.generate_tokens("q", cfg(gemini_api_key="k"))) == ["a", "b"]

    def late(p, s):
        yield "partial"
        raise GeminiError("x")
    monkeypatch.setattr(gemini, "generate_tokens", late)
    with pytest.raises(GeminiError):
        list(llm.generate_tokens("q", cfg(gemini_api_key="k")))


def test_embeddings_follow_embed_provider_without_fallback(monkeypatch):
    monkeypatch.setattr(ollama, "embed_texts", lambda t, s: np.ones((len(t), 2), dtype=np.float32))
    monkeypatch.setattr(gemini, "embed_texts", lambda t, s: np.zeros((len(t), 3), dtype=np.float32))
    assert llm.embed_texts(["a"], cfg(gemini_api_key="k")).shape == (1, 2)  # default stays on Ollama
    assert llm.embed_texts(["a"], cfg(gemini_api_key="k", embed_provider="gemini")).shape == (1, 3)


def test_gemini_embeddings_are_batched_and_normalised(monkeypatch):
    sizes = []

    def fake_post(settings, path, payload):
        sizes.append(len(payload["requests"]))
        assert payload["requests"][0]["outputDimensionality"] == 1024
        return {"embeddings": [{"values": [3.0, 4.0]} for _ in payload["requests"]]}

    monkeypatch.setattr(gemini, "_post", fake_post)
    out = gemini.embed_texts(list("abcde"), cfg(gemini_api_key="k", embed_batch_size=2))
    assert sizes == [2, 2, 1]
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)


def test_config_requires_key_for_gemini_only(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "STORAGE_BACKEND", "EMBED_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        get_settings()
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    assert get_settings().gemini_api_key is None


def test_gemini_embed_provider_records_gemini_model_name(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("EMBED_PROVIDER", "gemini")
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    assert get_settings().embed_model == "gemini-embedding-001"
