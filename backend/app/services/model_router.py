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

from app.core.config import Settings, get_db_setting, set_db_setting

log = logging.getLogger(__name__)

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


def router_status(settings: Settings) -> dict[str, Any]:
    now = time.time()
    models = model_order(settings)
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
        counts = dict(_usage.get("counts") or {})
    return {
        "cascade": [
            {"tier": f"Tier {i + 1} Flash", "resting": rests.get(m), "calls_today": counts.get(m, 0)}
            for i, m in enumerate(models)
        ],
        "active_tiers": sum(1 for m in models if m not in rests),
        "resting_tiers": len(rests),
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
