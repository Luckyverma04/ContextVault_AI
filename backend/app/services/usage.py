"""Per-user rolling 24-hour quota calculations and deterministic threshold notifications.

Adapted from ScriptForge Studio's `server/usage.js`.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence
from zoneinfo import ZoneInfo

DAY_SECONDS = 24 * 3600
_IST_TZ = ZoneInfo("Asia/Kolkata")


def format_clock(timestamp_sec: float | None) -> str | None:
    if timestamp_sec is None:
        return None
    dt = datetime.fromtimestamp(float(timestamp_sec), tz=timezone.utc).astimezone(_IST_TZ)
    hour = dt.strftime("%I").lstrip("0") or "12"
    return f"{hour}:{dt.strftime('%M')} {dt.strftime('%p').lower()}"


def compute_usage(starts: Sequence[float], limit: int, *, now: float | None = None, is_admin: bool = False) -> dict[str, Any]:
    """Compute `{ limit, used, left, next_free_at, next_free }` for rolling 24 hours."""
    if is_admin or not limit or limit <= 0:
        return {"limit": 0, "unlimited": True}
    ts_now = now if now is not None else datetime.now(timezone.utc).timestamp()
    live = sorted(float(t) for t in starts if float(t) > ts_now - DAY_SECONDS and float(t) <= ts_now)
    used = len(live)
    next_free_ts = (live[0] + DAY_SECONDS) if used else None
    return {
        "limit": int(limit),
        "used": used,
        "left": max(0, int(limit) - used),
        "unlimited": False,
        "next_free_at": datetime.fromtimestamp(next_free_ts, tz=timezone.utc).isoformat() if next_free_ts else None,
        "next_free": format_clock(next_free_ts),
    }


def limit_notices(
    starts: Sequence[float],
    limit: int,
    *,
    now: float | None = None,
    since_sec: float | None = None,
    is_admin: bool = False,
) -> list[dict[str, Any]]:
    """Compute deterministic 80%-used, limit-reached, and freed-up threshold notifications."""
    if is_admin or not limit or limit <= 0:
        return []
    ts_now = now if now is not None else datetime.now(timezone.utc).timestamp()
    floor_sec = since_sec if since_sec is not None else (ts_now - 14 * DAY_SECONDS)
    threshold = max(1, int(-(-(limit * 0.8) // 1)))

    events: list[tuple[float, int]] = []
    for t in starts:
        ft = float(t)
        events.append((ft, 1))
        events.append((ft + DAY_SECONDS, -1))
    events.sort(key=lambda item: (item[0], item[1]))

    sorted_starts = sorted(float(s) for s in starts)
    out: list[dict[str, Any]] = []
    count = 0
    warned = False
    full = False
    idx = 0
    n = len(events)

    while idx < n:
        t = events[idx][0]
        if t > ts_now:
            break
        while idx < n and events[idx][0] == t:
            count += events[idx][1]
            idx += 1

        def _next_free_ts(at_ts: float) -> float | None:
            live = [x for x in sorted_starts if (at_ts - DAY_SECONDS) < x <= at_ts]
            return (live[0] + DAY_SECONDS) if live else None

        stamp_iso = datetime.fromtimestamp(t, tz=timezone.utc).isoformat()
        stamp_key = int(round(t * 1000))
        if count >= limit and not full:
            full = True
            warned = True
            if t >= floor_sec:
                clock = format_clock(_next_free_ts(t)) or "soon"
                out.append({
                    "id": f"lim-full-{stamp_key}",
                    "kind": "limit_full",
                    "at": stamp_iso,
                    "tone": "danger",
                    "title": "Daily generation limit reached",
                    "detail": f"Daily limit reached. You can start more runs at {clock}.",
                    "badge": "Limit",
                })
        elif count >= threshold and count < limit and not warned:
            warned = True
            if t >= floor_sec:
                left = max(0, limit - count)
                clock = format_clock(_next_free_ts(t)) or "soon"
                unit = "run" if left == 1 else "runs"
                out.append({
                    "id": f"lim-80-{stamp_key}",
                    "kind": "limit_80",
                    "at": stamp_iso,
                    "tone": "warn",
                    "title": f"{left} daily {unit} remaining",
                    "detail": f"80% of daily allowance used. Next slot frees up at {clock}.",
                    "badge": "Quota",
                })
        if count < limit and full:
            full = False
            if t >= floor_sec:
                left = max(0, limit - count)
                unit = "run" if left == 1 else "runs"
                out.append({
                    "id": f"lim-freed-{stamp_key}",
                    "kind": "limit_freed",
                    "at": stamp_iso,
                    "tone": "success",
                    "title": "Daily quota freed up",
                    "detail": f"Your daily quota has freed up. You can start {left} {unit} again.",
                    "badge": "Quota",
                })
        if count < threshold:
            warned = False
    return out
