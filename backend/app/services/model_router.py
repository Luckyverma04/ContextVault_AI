"""Model cascade, error classification, persisted cooldowns, and deterministic fault injection.

Adapted from ScriptForge Studio's `models.js` / `fake-gemini.js` with ContextVault's
strict lower-Flash fallback rule (no 2.5 or Pro models on limit fallbacks).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
from threading import Lock
import time
from typing import Any
from zoneinfo import ZoneInfo

from app.core.config import PROVIDER_SLOTS, Settings, get_db_setting, get_runtime_provider_vault, set_db_setting
from app.services.ollama import OllamaError

log = logging.getLogger(__name__)


class FailoverPermissionRequiredError(OllamaError):
    """Raised when a rate limit / overload occurs and auto_failover is OFF so the user can approve switching."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        cooldown_seconds: int = 60,
        failed_slot_id: str = "",
        failed_slot_label: str = "Primary Engine",
        available_backup_slot: str | None = None,
        backup_label: str | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = "LIMIT_REACHED_PERMISSION_REQUIRED"
        self.cooldown_seconds = max(1, int(cooldown_seconds or 60))
        self.failed_slot_id = failed_slot_id
        self.failed_slot_label = failed_slot_label
        self.available_backup_slot = available_backup_slot
        self.backup_label = backup_label


INGESTION_ONLY_TASKS = frozenset({
    "upload",
    "ingestion",
    "media_extract",
    "study_kit",
    "study_kit_initial",
    "heavy_analysis",
})

TASK_PROVIDER_PRIORITY: dict[str, tuple[str, ...]] = {
    # Tier A — Upload & Heavy Ingestion ONLY (protected quota; never drained by live chat/interview)
    "upload": ("cloud_primary",),
    "ingestion": ("cloud_primary",),
    "media_extract": ("cloud_primary",),
    "study_kit": ("cloud_primary",),
    "study_kit_initial": ("cloud_primary",),
    "heavy_analysis": ("cloud_primary",),
    # Tier B — Live Interactive Engine (Fast Edge primary -> Local/Cloud Vault automatic backup -> Cloud backups; excludes cloud_primary)
    "chat": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "qa": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "fast_qa": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "interview": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "audio_interview": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "audio_prefetch": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "jd_questions": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "ask_inside": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "viva_eval": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "quiz": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
    "audio_stt": ("fast_edge", "local_vault"),
    "default": ("fast_edge", "local_vault", "backup_router", "deep_neural"),
}


def is_local_endpoint_url(url: str) -> bool:
    """Return True when an OpenAI-compatible base URL points to a loopback/local runtime."""
    low = (url or "").strip().lower()
    return any(host in low for host in ("localhost", "127.0.0.1", "[::1]", "host.docker.internal", "0.0.0.0"))

_LA_TZ = ZoneInfo("America/Los_Angeles")
_IST_TZ = ZoneInfo("Asia/Kolkata")
OVERLOAD_BACKOFF_SEC = (60, 120, 300, 600, 900)
MAX_WAIT_SEC = 150

_lock = Lock()
_resting: dict[str, dict[str, Any]] = {}
_streak: dict[str, int] = {}
_usage: dict[str, Any] = {"day": "", "key": "", "counts": {}}
_db_persistence_enabled = True


def _google_day(now: float | None = None) -> str:
    dt = datetime.fromtimestamp(now if now is not None else time.time(), tz=timezone.utc).astimezone(_LA_TZ)
    return dt.strftime("%Y-%m-%d")


def next_pacific_midnight(now: float | None = None) -> float:
    """Next midnight in America/Los_Angeles (+60s safety margin) as Unix seconds."""
    ts = now if now is not None else time.time()
    la_now = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(_LA_TZ)
    tomorrow = (la_now + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
    return tomorrow.timestamp()


def ist_reset_label(timestamp_sec: float | None = None) -> str:
    ts = timestamp_sec if timestamp_sec is not None else next_pacific_midnight()
    dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(_IST_TZ)
    hour = dt.strftime("%I").lstrip("0") or "12"
    return f"{hour}:{dt.strftime('%M')} {dt.strftime('%p').lower()} IST"


def _parse_retry_seconds(raw_delay: Any) -> int | None:
    if raw_delay is None:
        return None
    text = str(raw_delay).strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        val = float(text)
        return max(1, int(-(-val // 1))) if val > 0 else None
    except (TypeError, ValueError):
        return None


def classify_error(status_code: int, body_text: str) -> dict[str, Any]:
    """Classify a Cloud AI error payload into `day`, `minute`, `quota`, `overloaded`, `missing`, or `bad_param`."""
    parsed: dict[str, Any] = {}
    try:
        loaded = json.loads(body_text or "{}")
        if isinstance(loaded, dict):
            parsed = loaded
    except ValueError:
        pass

    err = parsed.get("error") if isinstance(parsed.get("error"), dict) else {}
    details = err.get("details") if isinstance(err.get("details"), list) else []
    quota = next((d for d in details if isinstance(d, dict) and "QuotaFailure" in str(d.get("@type") or "")), None)
    retry = next((d for d in details if isinstance(d, dict) and "RetryInfo" in str(d.get("@type") or "")), None)

    retry_sec = _parse_retry_seconds(retry.get("retryDelay") if isinstance(retry, dict) else None)
    violations = quota.get("violations") if isinstance(quota, dict) and isinstance(quota.get("violations"), list) else []
    ids = " ".join(f"{v.get('quotaId', '')} {v.get('quotaMetric', '')}" for v in violations if isinstance(v, dict))
    raw_msg = str(err.get("message") or body_text or "")
    cleaned_msg = re.sub(r"\s+", " ", raw_msg).strip()[:400]

    if status_code == 400 and "thinking" in raw_msg.lower():
        return {"kind": "bad_param", "wait_sec": 0, "detail": "Unsupported thinking parameter", "message": cleaned_msg}

    if status_code == 404:
        return {"kind": "missing", "wait_sec": 86400, "detail": "Model unavailable for active key", "message": cleaned_msg}

    if status_code == 429:
        limit_val = violations[0].get("quotaValue") if violations and isinstance(violations[0], dict) else None
        if re.search(r"PerDay|per\s+day", f"{ids} {raw_msg}", re.IGNORECASE):
            wait_sec = max(60, int(next_pacific_midnight() - time.time()))
            suffix = f" ({limit_val})" if limit_val else ""
            return {"kind": "day", "wait_sec": wait_sec, "detail": f"Daily limit{suffix}", "message": cleaned_msg}
        if re.search(r"PerMinute|per\s+minute", f"{ids} {raw_msg}", re.IGNORECASE):
            kind_detail = "Per-minute token limit" if "token" in ids.lower() else "Per-minute request limit"
            return {"kind": "minute", "wait_sec": max(10, retry_sec or 60), "detail": kind_detail, "message": cleaned_msg}
        return {"kind": "quota", "wait_sec": max(30, retry_sec or 120), "detail": "Quota limit", "message": cleaned_msg}

    if status_code >= 500 or status_code == 0:
        return {"kind": "overloaded", "wait_sec": 60, "detail": "Cloud AI Engine temporarily overloaded", "message": cleaned_msg}

    return {"kind": "rejected", "wait_sec": 0, "detail": f"Request rejected ({status_code})", "message": cleaned_msg}


def _persist_cooldowns(session=None) -> None:
    if session is None or not _db_persistence_enabled:
        return
    try:
        now = time.time()
        with _lock:
            keep = {m: dict(info) for m, info in _resting.items() if float(info.get("until", 0)) > now + 5}
            usage_copy = dict(_usage)
        set_db_setting(session, "model_rests", json.dumps(keep))
        set_db_setting(session, "model_usage", json.dumps(usage_copy))
    except Exception:
        pass


def load_cooldowns(session) -> int:
    """Restore persisted model rests & usage counts from PostgreSQL on startup."""
    loaded = 0
    try:
        now = time.time()
        raw_rests = get_db_setting(session, "model_rests")
        raw_usage = get_db_setting(session, "model_usage")
        with _lock:
            if raw_rests:
                data = json.loads(raw_rests)
                if isinstance(data, dict):
                    for model, info in data.items():
                        if isinstance(info, dict) and float(info.get("until", 0)) > now:
                            _resting[model] = info
                            loaded += 1
            if raw_usage:
                udata = json.loads(raw_usage)
                if isinstance(udata, dict) and udata.get("day") == _google_day(now):
                    _usage["day"] = udata["day"]
                    _usage["key"] = str(udata.get("key") or "")
                    _usage["counts"] = dict(udata.get("counts") or {})
    except Exception:
        log.debug("Could not load persisted model cooldowns.", exc_info=True)
    return loaded


def rest_model(model: str, info: dict[str, Any], *, session=None, key_last4: str = "") -> int:
    """Put a model on cooldown and escalate overload backoff streaks cleanly."""
    if not model or not info:
        return 0
    kind = str(info.get("kind") or "overloaded")
    wait_sec = int(info.get("wait_sec") or 60)
    with _lock:
        if kind == "overloaded":
            idx = min(_streak.get(model, 0), len(OVERLOAD_BACKOFF_SEC) - 1)
            wait_sec = OVERLOAD_BACKOFF_SEC[idx]
            _streak[model] = _streak.get(model, 0) + 1
        until = time.time() + max(1, wait_sec)
        _resting[model] = {
            "until": until,
            "kind": kind,
            "detail": str(info.get("detail") or ""),
            "message": str(info.get("message") or ""),
            "key": key_last4,
            "at": time.time(),
        }
    _persist_cooldowns(session)
    return wait_sec


def resting_until(model: str) -> float:
    with _lock:
        entry = _resting.get(model)
        if not entry:
            return 0.0
        until = float(entry.get("until") or 0)
        if until <= time.time():
            _resting.pop(model, None)
            return 0.0
        return until


def clear_model(model: str, *, session=None) -> bool:
    with _lock:
        was = model in _resting
        _resting.pop(model, None)
        _streak.pop(model, None)
    if was:
        _persist_cooldowns(session)
    return was


def clear_all(*, session=None) -> int:
    with _lock:
        count = len(_resting)
        _resting.clear()
        _streak.clear()
        _usage["day"] = _google_day()
        _usage["key"] = ""
        _usage["counts"] = {}
    _persist_cooldowns(session)
    return count


def count_request(model: str, key_last4: str = "", *, session=None) -> int:
    day = _google_day()
    with _lock:
        if _usage["day"] != day or (key_last4 and _usage["key"] and _usage["key"] != key_last4):
            _usage["day"] = day
            _usage["key"] = key_last4
            _usage["counts"] = {}
        elif key_last4 and not _usage["key"]:
            _usage["key"] = key_last4
        counts = _usage["counts"]
        counts[model] = int(counts.get(model, 0)) + 1
        current = counts[model]
    _persist_cooldowns(session)
    return current


def is_allowed_lower_flash(model_name: str) -> bool:
    """Enforce ContextVault's lower-Flash fallback rule: only 3.x < 3.5 Flash models (no 2.5 or Pro)."""
    match = re.fullmatch(r"gemini-(\d+)\.(\d+)-flash(?:-lite)?", (model_name or "").strip().lower())
    if not match:
        return False
    version = tuple(map(int, match.groups()))
    return version < (3, 5) and version != (2, 5)


def model_order(settings: Settings) -> list[str]:
    """Ordered primary + lower-Flash fallback chain (<3.5 Flash only, never 2.5 or Pro)."""
    primary = (settings.gemini_model or "").strip() or "gemini-3.8-flash"
    raw_chain: list[str] = [primary]
    chain_str = getattr(settings, "gemini_flash_fallback_chain", "") or ""
    raw_chain.extend(part.strip() for part in chain_str.split(",") if part.strip())
    fb = (getattr(settings, "gemini_fallback_model", "") or "").strip()
    if fb:
        raw_chain.append(fb)

    ordered: list[str] = []
    seen: set[str] = set()
    for idx, name in enumerate(raw_chain):
        if not name or name in seen:
            continue
        if idx > 0 and not is_allowed_lower_flash(name):
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def available_models(settings: Settings) -> list[str]:
    return [m for m in model_order(settings) if resting_until(m) == 0.0]


def rest_slot(slot_id: str, info: dict[str, Any], *, session=None, key_last4: str = "") -> int:
    """Put a specific provider key slot (`provider:idx`) into persisted cooldown."""
    return rest_model(f"slot:{slot_id}", info, session=session, key_last4=key_last4)


def slot_resting_until(slot_id: str) -> float:
    return resting_until(f"slot:{slot_id}")


def clear_slot(slot_id: str, *, session=None) -> bool:
    return clear_model(f"slot:{slot_id}", session=session)


def select_candidate_slots(
    vault: dict | None,
    task_type: str = "default",
    *,
    mode: str = "auto",
    target_slot_id: str | None = None,
    skip_slots: set[str] | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Return ordered, non-resting provider/key slots suited to `task_type` and `mode`."""
    resolved_vault = vault or get_runtime_provider_vault(settings)
    providers = resolved_vault.get("providers") or {}
    norm_mode = (mode or "auto").strip().lower()
    skipped = skip_slots or set()

    def _local_vault_slots() -> list[dict[str, Any]]:
        lv = providers.get("local_vault") or {}
        if not lv.get("enabled", True):
            return []
        lv_meta = PROVIDER_SLOTS["local_vault"]
        lv_base = str(lv.get("base_url") or (settings.ollama_url if settings else "") or lv_meta["default_base_url"]).strip()
        lv_model = str(lv.get("model") or (settings.llm_model if settings else "") or lv_meta["default_model"]).strip()
        if lv_model == "llama3.2":
            lv_model = lv_meta["default_model"]
        out: list[dict[str, Any]] = []
        lv_keys = lv.get("keys") or []
        for idx, entry in enumerate(lv_keys):
            if not entry.get("enabled", True):
                continue
            api_key = str(entry.get("api_key") or "").strip()
            if not api_key:
                continue
            sid = str(entry.get("id") or f"local_vault:{idx}")
            if sid in skipped or slot_resting_until(sid) > 0:
                continue
            out.append({
                "slot_id": sid,
                "provider": "local_vault",
                "label": str(entry.get("label") or f"{lv_meta['label']} Key #{idx + 1}"),
                "role_badge": lv_meta.get("role_badge", ""),
                "api_key": api_key,
                "keyless_local": False,
                "base_url": lv_base,
                "model": lv_model,
            })
        if not out and (is_local_endpoint_url(lv_base) or not lv_keys):
            sid = "local_vault:0"
            if sid not in skipped and slot_resting_until(sid) == 0.0 and is_local_endpoint_url(lv_base):
                out.append({
                    "slot_id": sid,
                    "provider": "local_vault",
                    "label": lv_meta["label"],
                    "role_badge": lv_meta.get("role_badge", ""),
                    "api_key": "ollama",
                    "keyless_local": True,
                    "base_url": lv_base,
                    "model": lv_model,
                })
        return out

    if norm_mode in {"ollama", "local"}:
        lv = providers.get("local_vault") or {}
        if not lv.get("enabled", True):
            return []
        local_slots = _local_vault_slots()
        if local_slots:
            return local_slots
        lv_meta = PROVIDER_SLOTS["local_vault"]
        return [{
            "slot_id": "local_vault:0",
            "provider": "local_vault",
            "label": lv_meta["label"],
            "role_badge": lv_meta.get("role_badge", ""),
            "api_key": "ollama",
            "keyless_local": True,
            "base_url": str(lv.get("base_url") or (settings.ollama_url if settings else lv_meta["default_base_url"])).strip(),
            "model": str(lv.get("model") or (settings.llm_model if settings else lv_meta["default_model"])).strip(),
        }]

    priority = TASK_PROVIDER_PRIORITY.get(task_type, TASK_PROVIDER_PRIORITY["default"])
    include_local = norm_mode in {"auto", "cloud", "gemini"}

    expanded: list[dict[str, Any]] = []
    for pid in priority:
        if pid == "local_vault":
            if include_local:
                expanded.extend(_local_vault_slots())
            continue
        prov = providers.get(pid) or {}
        if not prov.get("enabled", False):
            continue
        meta = PROVIDER_SLOTS[pid]
        base_url = str(prov.get("base_url") or meta["default_base_url"]).strip()
        model = str(prov.get("model") or meta["default_model"]).strip()
        keys = prov.get("keys") or []
        for idx, entry in enumerate(keys):
            if not entry.get("enabled", True):
                continue
            api_key = str(entry.get("api_key") or "").strip()
            if not api_key:
                continue
            sid = str(entry.get("id") or f"{pid}:{idx}")
            if sid in skipped or slot_resting_until(sid) > 0:
                continue
            expanded.append({
                "slot_id": sid,
                "provider": pid,
                "label": str(entry.get("label") or f"{meta['label']} #{idx + 1}"),
                "role_badge": meta.get("role_badge", ""),
                "api_key": api_key,
                "keyless_local": False,
                "base_url": base_url,
                "model": model,
            })
        # Fallback for cloud_primary when primary lower-Flash tier is configured via Settings directly
        if pid == "cloud_primary" and settings and settings.gemini_api_key and not keys:
            sid = "cloud_primary:0"
            if sid not in skipped and slot_resting_until(sid) == 0.0:
                expanded.append({
                    "slot_id": sid,
                    "provider": "cloud_primary",
                    "label": "Turbo Cloud Slot A Key #1",
                    "role_badge": meta.get("role_badge", ""),
                    "api_key": settings.gemini_api_key,
                    "keyless_local": False,
                    "base_url": base_url,
                    "model": settings.gemini_model or model,
                })

    if target_slot_id:
        for idx, slot in enumerate(expanded):
            if slot["slot_id"] == target_slot_id:
                return [slot, *expanded[:idx], *expanded[idx + 1 :]]
        # Honor an explicitly approved slot outside the normal tier priority if requested
        target_pid = target_slot_id.split(":", 1)[0]
        prov = providers.get(target_pid) or {}
        meta = PROVIDER_SLOTS.get(target_pid)
        if meta:
            for idx, entry in enumerate(prov.get("keys") or []):
                sid = str(entry.get("id") or f"{target_pid}:{idx}")
                api_key = str(entry.get("api_key") or "").strip()
                if sid == target_slot_id and api_key and entry.get("enabled", True):
                    explicit = {
                        "slot_id": sid,
                        "provider": target_pid,
                        "label": str(entry.get("label") or f"{meta['label']} #{idx + 1}"),
                        "role_badge": meta.get("role_badge", ""),
                        "api_key": api_key,
                        "keyless_local": False,
                        "base_url": str(prov.get("base_url") or meta["default_base_url"]).strip(),
                        "model": str(prov.get("model") or meta["default_model"]).strip(),
                    }
                    return [explicit, *expanded]
    return expanded


def router_status(settings: Settings, vault: dict | None = None) -> dict[str, Any]:
    now = time.time()
    models = model_order(settings)
    resolved_vault = vault or get_runtime_provider_vault(settings)
    providers = resolved_vault.get("providers") or {}
    with _lock:
        rests = {
            m: {
                "kind": _resting[m].get("kind"),
                "detail": _resting[m].get("detail"),
                "until_iso": datetime.fromtimestamp(float(_resting[m]["until"]), tz=timezone.utc).isoformat(),
                "seconds_left": max(1, int(float(_resting[m]["until"]) - now)),
            }
            for m in models
            if m in _resting and float(_resting[m].get("until") or 0) > now
        }
        slot_rests = {
            k[5:]: {
                "kind": v.get("kind"),
                "detail": v.get("detail"),
                "seconds_left": max(1, int(float(v.get("until") or 0) - now)),
            }
            for k, v in _resting.items()
            if k.startswith("slot:") and float(v.get("until") or 0) > now
        }
        counts = dict(_usage.get("counts") or {})

    slot_rows: list[dict[str, Any]] = []
    for pid, meta in PROVIDER_SLOTS.items():
        prov = providers.get(pid) or {}
        if pid == "local_vault":
            if prov.get("enabled", True):
                lv_keys = [e for e in (prov.get("keys") or []) if e.get("enabled", True) and str(e.get("api_key") or "").strip()]
                if lv_keys:
                    for idx, entry in enumerate(lv_keys):
                        sid = str(entry.get("id") or f"{pid}:{idx}")
                        slot_rows.append({
                            "slot_id": sid,
                            "provider": pid,
                            "label": str(entry.get("label") or f"{meta['label']} Key #{idx + 1}"),
                            "role_badge": meta.get("role_badge", ""),
                            "resting": slot_rests.get(sid),
                            "calls_today": counts.get(f"slot:{sid}", counts.get(sid, 0)),
                        })
                else:
                    slot_rows.append({
                        "slot_id": "local_vault:0",
                        "provider": pid,
                        "label": meta["label"],
                        "role_badge": meta.get("role_badge", ""),
                        "resting": slot_rests.get("local_vault:0"),
                        "calls_today": counts.get("slot:local_vault:0", 0),
                    })
            continue
        for idx, entry in enumerate(prov.get("keys") or []):
            if not entry.get("enabled", True):
                continue
            sid = str(entry.get("id") or f"{pid}:{idx}")
            slot_rows.append({
                "slot_id": sid,
                "provider": pid,
                "label": str(entry.get("label") or f"{meta['label']} #{idx + 1}"),
                "role_badge": meta.get("role_badge", ""),
                "resting": slot_rests.get(sid),
                "calls_today": counts.get(f"slot:{sid}", counts.get(sid, 0)),
            })

    return {
        "cascade": [
            {"tier": f"Tier {i + 1} Flash", "resting": rests.get(m), "calls_today": counts.get(m, 0)}
            for i, m in enumerate(models)
        ],
        "slots": slot_rows,
        "auto_failover": bool(resolved_vault.get("auto_failover", True)),
        "active_tiers": sum(1 for m in models if m not in rests),
        "resting_tiers": len(rests) + len(slot_rests),
        "next_daily_reset_ist": ist_reset_label(),
    }


# ---- Deterministic Fault Injection (FAKE_QUOTA_FILE / FAKE_AI) ----------------------------------

_inline_faults: dict[str, dict[str, Any]] = {}


def set_fake_faults(faults: dict[str, dict[str, Any]] | None) -> None:
    """Programmatic hook for unit tests to inject deterministic 429/503/400/file faults."""
    _inline_faults.clear()
    if faults:
        _inline_faults.update(faults)


def _fault_spec() -> dict[str, Any]:
    if _inline_faults:
        return _inline_faults
    path = os.getenv("FAKE_QUOTA_FILE", "").strip()
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def check_fake_fault(model: str) -> tuple[int, str] | None:
    spec = _fault_spec().get(model)
    if not isinstance(spec, dict):
        return None
    status = int(spec.get("status") or 429)
    body = spec.get("body") if isinstance(spec.get("body"), dict) else {"error": {"message": str(spec.get("message") or "Injected fault")}}
    return status, json.dumps(body)


def check_fake_file_state(file_name: str) -> str | None:
    files_map = _fault_spec().get("_files")
    if not isinstance(files_map, dict):
        return None
    return files_map.get(file_name) or files_map.get("*")
