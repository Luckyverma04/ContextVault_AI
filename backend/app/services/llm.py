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
from contextlib import contextmanager
from contextvars import ContextVar
import dataclasses
import logging
import re

import numpy as np

from app.core.config import Settings, get_runtime_provider_vault
from app.services import gemini, model_router, ollama, openai_compat
from app.services.gemini import GeminiError
from app.services.model_router import FailoverPermissionRequiredError

log = logging.getLogger(__name__)

_policy_ctx: ContextVar[dict | None] = ContextVar("llm_failover_policy", default=None)
_last_dispatch_info: ContextVar[dict | None] = ContextVar("llm_last_dispatch_info", default=None)


def get_last_dispatch_info() -> dict[str, object]:
    """Return subtle routing telemetry (engine_used, provider, failover_recovered) from the last call."""
    info = _last_dispatch_info.get()
    return dict(info) if isinstance(info, dict) else {}


def token_budget_for_task(
    task_type: str = "default",
    *,
    vault: dict | None = None,
    settings: Settings | None = None,
    mode: str = "auto",
) -> dict[str, int | bool]:
    """Return compact token budgets when routing through free-tier Fast Edge (~7k-8k TPM safe)."""
    policy = _policy_ctx.get() or {}
    resolved_vault = vault or policy.get("vault") or get_runtime_provider_vault(settings)
    resolved_mode = normalize_mode_alias(mode) or (settings.llm_provider if settings else "auto")
    candidates = model_router.select_candidate_slots(
        resolved_vault,
        task_type or str(policy.get("task_type") or "default"),
        mode=resolved_mode,
        target_slot_id=policy.get("target_slot_id"),
        settings=settings,
    )
    if candidates and candidates[0].get("provider") == "fast_edge":
        return {
            "compact": True,
            "max_context_chars": 10000,
            "max_chunks": 6,
            "max_history_turns": 3,
            "max_output_tokens": 900,
        }
    return {
        "compact": False,
        "max_context_chars": 28000,
        "max_chunks": 12,
        "max_history_turns": 6,
        "max_output_tokens": 2048,
    }


@contextmanager
def failover_policy_context(
    *,
    permission_gated: bool = True,
    auto_failover: bool = False,
    approved_fallback: bool = False,
    target_slot_id: str | None = None,
    task_type: str = "default",
    vault: dict | None = None,
):
    """Attach task-routing and zero-blind-retry failover policy for the current call."""
    token = _policy_ctx.set({
        "permission_gated": permission_gated,
        "auto_failover": auto_failover,
        "approved_fallback": approved_fallback,
        "target_slot_id": target_slot_id,
        "task_type": task_type,
        "vault": vault,
    })
    try:
        yield
    finally:
        _policy_ctx.reset(token)

_VENDOR_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bGEMINI_API_KEY\b|\bGOOGLE_API_KEY\b"), "Cloud AI API key"),
    (re.compile(r"\bgemini-[a-z0-9._-]+\b", re.IGNORECASE), "Cloud AI Engine"),
    (re.compile(r"\bGoogle\s+Gemini\b|\bGemini\b", re.IGNORECASE), "Cloud AI Engine"),
    (re.compile(r"\bGroq\b", re.IGNORECASE), "Fast Edge Engine"),
    (re.compile(r"\bOpenRouter\b", re.IGNORECASE), "Backup Cloud Router"),
    (re.compile(r"\bDeepSeek\b|\bdeepseek-[a-z0-9._-]+\b", re.IGNORECASE), "Deep Neural Engine"),
    (re.compile(r"\bwhisper-[a-z0-9._-]+\b", re.IGNORECASE), "Audio Speech Engine"),
    (re.compile(r"\bOllama\b", re.IGNORECASE), "Local Vault Engine"),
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


def _has_multi_provider_vault(settings: Settings, policy: dict | None) -> bool:
    if policy and policy.get("permission_gated"):
        return True
    vault = (policy or {}).get("vault") or get_runtime_provider_vault(settings)
    providers = vault.get("providers") or {}
    for pid in ("fast_edge", "backup_router", "deep_neural", "local_vault"):
        prov = providers.get(pid) or {}
        if prov.get("enabled") and any(k.get("enabled", True) and k.get("api_key") for k in (prov.get("keys") or [])):
            return True
    cloud_keys = (providers.get("cloud_primary") or {}).get("keys") or []
    return len([k for k in cloud_keys if k.get("enabled", True) and k.get("api_key")]) > 1


def _run_slot(slot: dict, prompt: str, settings: Settings, *, json_mode: bool = False, max_output_tokens: int = 2048):
    pid = slot["provider"]
    effective_max_tokens = min(max_output_tokens, 1600) if pid == "fast_edge" else max_output_tokens
    if pid == "cloud_primary":
        slot_settings = dataclasses.replace(
            settings,
            gemini_api_key=slot["api_key"],
            gemini_model=slot.get("model") or settings.gemini_model,
        )
        with gemini.single_hit_context(True):
            return gemini.generate_json(prompt, slot_settings, max_output_tokens=effective_max_tokens) if json_mode else gemini.generate(prompt, slot_settings)
    if pid == "local_vault":
        base_url = str(slot.get("base_url") or settings.ollama_url or "http://localhost:11434/v1").strip()
        use_openai_compat = "/v1" in base_url.lower() or "ollama.com" in base_url.lower() or not slot.get("keyless_local", True)
        if use_openai_compat:
            if json_mode:
                return openai_compat.generate_json(
                    prompt,
                    base_url=base_url,
                    api_key=str(slot.get("api_key") or "ollama"),
                    model=slot["model"],
                    temperature=settings.llm_temperature,
                    max_output_tokens=min(effective_max_tokens, 4096),
                    timeout=min(settings.request_timeout, 45.0),
                    slot_id=slot["slot_id"],
                    slot_label=slot["label"],
                )
            return openai_compat.generate(
                prompt,
                base_url=base_url,
                api_key=str(slot.get("api_key") or "ollama"),
                model=slot["model"],
                temperature=settings.llm_temperature,
                max_output_tokens=min(effective_max_tokens, 4096),
                timeout=min(settings.request_timeout, 45.0),
                slot_id=slot["slot_id"],
                slot_label=slot["label"],
            )
        local_settings = dataclasses.replace(
            settings,
            ollama_url=base_url,
            llm_model=slot.get("model") or settings.llm_model,
        )
        return ollama.generate_json(prompt, local_settings, max_output_tokens=min(effective_max_tokens, 6144)) if json_mode else ollama.generate(prompt, local_settings)
    if json_mode:
        return openai_compat.generate_json(
            prompt,
            base_url=slot["base_url"],
            api_key=slot["api_key"],
            model=slot["model"],
            temperature=settings.llm_temperature,
            max_output_tokens=effective_max_tokens,
            timeout=settings.request_timeout,
            slot_id=slot["slot_id"],
            slot_label=slot["label"],
        )
    return openai_compat.generate(
        prompt,
        base_url=slot["base_url"],
        api_key=slot["api_key"],
        model=slot["model"],
        temperature=settings.llm_temperature,
        max_output_tokens=effective_max_tokens,
        timeout=settings.request_timeout,
        slot_id=slot["slot_id"],
        slot_label=slot["label"],
    )


def _protected_cloud_fallback(vault: dict, skip_slots: set[str]) -> dict | None:
    """Return an active non-resting cloud_primary slot only for explicit user-approved fallback."""
    slots = model_router.select_candidate_slots(vault, "study_kit", mode="cloud", skip_slots=skip_slots)
    return slots[0] if slots else None


def _dispatch_with_failover(prompt: str, settings: Settings, *, json_mode: bool = False, max_output_tokens: int = 2048):
    _last_dispatch_info.set(None)
    policy = _policy_ctx.get() or {}
    vault = policy.get("vault") or get_runtime_provider_vault(settings)
    task_type = str(policy.get("task_type") or "default")
    auto_failover = bool(policy.get("auto_failover", vault.get("auto_failover", True)))
    approved_fallback = bool(policy.get("approved_fallback", False))
    target_slot_id = policy.get("target_slot_id")
    mode = settings.llm_provider or "auto"

    candidates = model_router.select_candidate_slots(
        vault,
        task_type,
        mode=mode,
        target_slot_id=target_slot_id,
        settings=settings,
    )
    if not candidates:
        raise GeminiError("All configured AI engines are currently in cooldown or unconfigured.")

    failed_ids: set[str] = set()
    idx = 0
    while idx < len(candidates):
        slot = candidates[idx]
        try:
            result = _run_slot(slot, prompt, settings, json_mode=json_mode, max_output_tokens=max_output_tokens)
            _last_dispatch_info.set({
                "engine_used": slot.get("label") or "AI Engine",
                "provider": slot.get("provider") or "",
                "slot_id": slot.get("slot_id") or "",
                "failover_recovered": idx > 0,
            })
            return result
        except (GeminiError, ollama.OllamaError) as exc:
            status_code = getattr(exc, "status_code", None)
            msg_low = str(exc).lower()
            is_limit_or_load = (
                status_code in (429, 500, 502, 503, 504)
                or "rate limit" in msg_low
                or "high demand" in msg_low
                or "overloaded" in msg_low
                or "cannot reach" in msg_low
                or "unreachable" in msg_low
                or "timed out" in msg_low
            )
            if is_limit_or_load:
                wait_sec = int(getattr(exc, "cooldown_seconds", 60) or 60)
                info = {"kind": getattr(exc, "error_kind", "overloaded") or "overloaded", "wait_sec": wait_sec, "detail": str(exc)[:120]}
                wait_sec = model_router.rest_slot(slot["slot_id"], info, key_last4=(slot.get("api_key") or "")[-4:])
                failed_ids.add(slot["slot_id"])
                backup = candidates[idx + 1] if idx + 1 < len(candidates) else None
                if auto_failover or approved_fallback:
                    if backup is not None:
                        idx += 1
                        continue
                    # Interactive chain exhausted: never silently drain protected cloud_primary upload quota.
                    if task_type not in model_router.INGESTION_ONLY_TASKS and not approved_fallback:
                        protected = _protected_cloud_fallback(vault, failed_ids)
                        if protected is not None:
                            raise FailoverPermissionRequiredError(
                                f"{slot['label']} limit reached (resets in {wait_sec}s). Interactive backup slots are unavailable — switch to protected {protected['label']}?",
                                status_code=429 if status_code == 429 else 503,
                                cooldown_seconds=wait_sec,
                                failed_slot_id=slot["slot_id"],
                                failed_slot_label=slot["label"],
                                available_backup_slot=protected["slot_id"],
                                backup_label=protected["label"],
                            ) from None
                    raise
                if backup is not None:
                    raise FailoverPermissionRequiredError(
                        f"{slot['label']} limit reached (resets in {wait_sec}s). Switch to {backup['label']} to retry?",
                        status_code=429 if status_code == 429 else 503,
                        cooldown_seconds=wait_sec,
                        failed_slot_id=slot["slot_id"],
                        failed_slot_label=slot["label"],
                        available_backup_slot=backup["slot_id"],
                        backup_label=backup["label"],
                    ) from None
                raise FailoverPermissionRequiredError(
                    f"{slot['label']} limit reached (resets in {wait_sec}s). No backup slot is currently configured.",
                    status_code=429 if status_code == 429 else 503,
                    cooldown_seconds=wait_sec,
                    failed_slot_id=slot["slot_id"],
                    failed_slot_label=slot["label"],
                    available_backup_slot=None,
                    backup_label=None,
                ) from None
            raise


def generate(prompt: str, settings: Settings) -> str:
    policy = _policy_ctx.get()
    if _has_multi_provider_vault(settings, policy):
        return _dispatch_with_failover(prompt, settings, json_mode=False, max_output_tokens=settings.llm_max_output_tokens)
    if uses_gemini_for_generation(settings):
        try:
            return gemini.generate(prompt, settings)
        except GeminiError as exc:
            if not _fallback_allowed(settings):
                raise
            log.warning("Gemini failed (%s); falling back to Ollama.", exc)
    return ollama.generate(prompt, settings)


def generate_json(prompt: str, settings: Settings, *, max_output_tokens: int = 8192) -> dict:
    policy = _policy_ctx.get()
    if _has_multi_provider_vault(settings, policy):
        return _dispatch_with_failover(prompt, settings, json_mode=True, max_output_tokens=max_output_tokens)
    if uses_gemini_for_generation(settings):
        try:
            return gemini.generate_json(prompt, settings, max_output_tokens=max_output_tokens)
        except GeminiError as exc:
            if not _fallback_allowed(settings):
                raise
            log.warning("Gemini JSON generation failed (%s); falling back to Ollama.", exc)
    return ollama.generate_json(prompt, settings, max_output_tokens=min(max_output_tokens, 6144))


def generate_tokens(prompt: str, settings: Settings) -> Iterator[str]:
    policy = _policy_ctx.get()
    if _has_multi_provider_vault(settings, policy):
        text = _dispatch_with_failover(prompt, settings, json_mode=False, max_output_tokens=settings.llm_max_output_tokens)
        if text:
            yield text
        return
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
