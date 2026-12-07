"""Tests for Gemini RAG grounding, deduplicated batch embedding, history context, and FileStore model guard."""
import dataclasses
import json
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from app.core.config import Settings
from app.ingestion.models import Chunk, FileNode, FileStatus, Locator
from app.ingestion.pipeline import _embed_deduped
from app.services import gemini, ollama
from app.services.answering import answer_question, build_prompt, rewrite_query_with_history
from app.services.prompts import split_system_prompt
from app.storage.file_store import FileStore
from tests.conftest import fake_embed, fake_embed_query


def test_gemini_body_separates_system_instruction_and_sets_config():
    s = Settings(gemini_api_key="k", gemini_model="gemini-3.8-flash", llm_temperature=0.1, llm_max_output_tokens=1024)
    prompt = build_prompt("What is the notice period?", [])
    body = gemini._body(prompt, s)
    assert "systemInstruction" in body
    sys_text = body["systemInstruction"]["parts"][0]["text"]
    assert "NEVER use outside knowledge" in sys_text
    assert "<system_rules>" not in body["contents"][0]["parts"][0]["text"]
    assert body["generationConfig"]["maxOutputTokens"] == 1024
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW", "includeThoughts": False}


def test_gemini_body_sets_temperature_for_pre_36_models():
    s = Settings(gemini_api_key="k", gemini_model="gemini-2.5-flash", llm_temperature=0.15)
    body = gemini._body("<system_rules>Only context</system_rules>\nQ", s)
    assert body["generationConfig"]["temperature"] == 0.15
    assert body["contents"][0]["parts"][0]["text"] == "Q"


def test_gemini_text_of_filters_thought_parts():
    data = {
        "candidates": [{
            "content": {
                "parts": [
                    {"text": "Internal reasoning...", "thought": True},
                    {"text": "Grounded answer [1]."},
                ]
            }
        }]
    }
    assert gemini._text_of(data) == "Grounded answer [1]."


def test_split_system_prompt_roundtrip():
    sys_text, user_text = split_system_prompt("<system_rules>\nRules\n</system_rules>\n\nUser Q")
    assert sys_text == "Rules" and user_text == "User Q"
    assert split_system_prompt("Plain prompt") == (None, "Plain prompt")


def test_rewrite_query_with_history_enriches_referential_followups():
    history = [
        {"role": "user", "content": "What does the employment contract say about termination?"},
        {"role": "assistant", "content": "It requires 30 days notice [1]."},
    ]
    rewritten = rewrite_query_with_history("What about severance for it?", history)
    assert "employment contract" in rewritten and "severance" in rewritten
    standalone = rewrite_query_with_history("List all benefits, allowances, insurance plans, and bonus terms in detail", history)
    assert standalone.startswith("List all benefits")


def test_embed_deduped_skips_duplicate_texts_and_reports_progress():
    calls = []
    progress = []

    def tracking_embed(texts, _settings):
        calls.append(list(texts))
        return fake_embed(texts)

    s = Settings(embed_batch_size=2, embed_concurrency=1)
    vecs = _embed_deduped(
        ["alpha", "beta", "alpha", "gamma", "beta"],
        s,
        tracking_embed,
        on_progress=lambda stage, pct, detail: progress.append((stage, pct, detail)),
    )
    assert vecs.shape == (5, 256)
    assert np.allclose(vecs[0], vecs[2]) and np.allclose(vecs[1], vecs[4])
    assert sum(len(c) for c in calls) == 3  # only 3 unique texts embedded instead of 5
    assert progress and progress[-1][1] == 92


def test_file_store_blocks_silent_embedding_model_switch(tmp_path):
    s1 = Settings(index_path=tmp_path / "idx.joblib", embed_model="bge-m3")
    store1 = FileStore(s1)
    store1.begin_ingest()
    node = FileNode("f1", "f1", "doc.txt", "/doc.txt", "txt", 10, "a" * 64, FileStatus.INDEXED, chunk_count=1)
    chunk = Chunk("f1", "f1", "txt", "doc.txt", "hello world", Locator(line_start=1, line_end=1), 0)
    store1.add_file(node, [chunk], np.ones((1, 1024), dtype=np.float32))
    store1.flush()

    s2 = dataclasses.replace(s1, embed_model="gemini-embedding-001")
    with pytest.raises(ValueError, match="bge-m3"):
        FileStore(s2).open_search()
