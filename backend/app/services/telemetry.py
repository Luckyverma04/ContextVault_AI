"""Operational AI call telemetry, stage latency percentiles, upload timings, and CSV export.

Adapted from ScriptForge Studio's `server/analytics.js` and `server/upload-timings.js`.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import math
from threading import Lock
import time
from typing import Any, Sequence
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AiCallTelemetry, Document, UploadJob

_MAX_UPLOAD_PIECES = 200
_upload_lock = Lock()
_upload_pieces: list[dict[str, Any]] = []


def _short_id(raw_id: object) -> str:
    return hashlib.sha1(str(raw_id).encode("utf-8")).hexdigest()[:10]


def record_upload_piece(
    *,
    upload_id: object,
    actor_email: str | None,
    offset: int,
    bytes_count: int,
    size_bytes: int | None,
    duration_ms: float,
    done: bool = False,
    status_code: int = 200,
) -> dict[str, Any]:
    piece = {
        "upload": _short_id(upload_id),
        "by": actor_email,
        "at": datetime.now(timezone.utc).isoformat(),
        "offset": int(offset),
        "bytes": int(bytes_count),
        "size": int(size_bytes) if size_bytes is not None else None,
        "receive_ms": max(0, int(round(duration_ms))),
        "done": bool(done),
        "status": int(status_code),
    }
    with _upload_lock:
        _upload_pieces.append(piece)
        if len(_upload_pieces) > _MAX_UPLOAD_PIECES:
            del _upload_pieces[: len(_upload_pieces) - _MAX_UPLOAD_PIECES]
    return piece


def upload_timings_report() -> dict[str, Any]:
    with _upload_lock:
        snapshot = list(_upload_pieces)
    by_upload: dict[str, list[dict[str, Any]]] = {}
    for p in snapshot:
        by_upload.setdefault(p["upload"], []).append(p)

    summaries: list[dict[str, Any]] = []
    for uid, items in by_upload.items():
        ok_items = [p for p in items if p["status"] == 200]
        if not ok_items:
            continue
        total_bytes = sum(p["bytes"] for p in ok_items)
        recv_ms = sum(p["receive_ms"] for p in ok_items)
        mbps = round((total_bytes / 1_048_576) / (recv_ms / 1000.0), 2) if recv_ms > 0 else None
        summaries.append({
            "upload": uid,
            "by": ok_items[0]["by"],
            "pieces": len(ok_items),
            "total_mb": round(total_bytes / 1_048_576, 2),
            "receive_sec": round(recv_ms / 1000.0, 2),
            "mbps": mbps,
            "errors": sum(1 for p in items if p["status"] != 200),
            "done": any(p["done"] for p in ok_items),
        })
    summaries.reverse()
    return {"kept": len(snapshot), "max": _MAX_UPLOAD_PIECES, "uploads": summaries}


def log_ai_telemetry(
    session: Session | None,
    *,
    actor_user_id: uuid.UUID | None,
    resource_id: str | None,
    step: str,
    engine_tier: str,
    model_name: str,
    status: str = "ok",
    duration_ms: int = 0,
    token_count: int = 0,
    fallback_used: bool = False,
    error_kind: str | None = None,
) -> None:
    if session is None or not hasattr(session, "add"):
        return
    try:
        session.add(
            AiCallTelemetry(
                actor_user_id=actor_user_id,
                resource_id=str(resource_id)[:128] if resource_id else None,
                step=step[:64],
                engine_tier=engine_tier[:32],
                model_name=model_name[:64],
                status="error" if status == "error" else "ok",
                duration_ms=max(0, int(duration_ms)),
                token_count=max(0, int(token_count)),
                fallback_used=bool(fallback_used),
                error_kind=error_kind[:32] if error_kind else None,
            )
        )
    except Exception:
        pass


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * max(0.0, min(1.0, q))
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def _white_label_tier(engine_tier: str) -> str:
    return "Local Vault v2" if str(engine_tier).lower() in {"local", "ollama"} else "Turbo Cloud Neural v2"


def build_analytics_summary(
    session: Session,
    *,
    actor_user_id: uuid.UUID,
    is_admin: bool,
    days: int = 14,
) -> dict[str, Any]:
    since = datetime.now(timezone.utc) - timedelta(days=max(1, min(90, int(days))))

    tel_stmt = select(AiCallTelemetry).where(AiCallTelemetry.created_at >= since)
    if not is_admin:
        tel_stmt = tel_stmt.where(AiCallTelemetry.actor_user_id == actor_user_id)
    calls = list(session.scalars(tel_stmt))

    job_stmt = select(UploadJob).where(UploadJob.created_at >= since)
    if not is_admin:
        job_stmt = job_stmt.where(UploadJob.owner_id == actor_user_id)
    jobs = list(session.scalars(job_stmt))

    doc_stmt = select(Document)
    if not is_admin:
        doc_stmt = doc_stmt.where(Document.owner_id == actor_user_id)
    docs = list(session.scalars(doc_stmt))

    durations_ms = [float(c.duration_ms) for c in calls if c.status == "ok"]
    total_tokens = sum(int(c.token_count or 0) for c in calls)
    fallback_count = sum(1 for c in calls if c.fallback_used)
    ok_calls = sum(1 for c in calls if c.status == "ok")
    err_calls = sum(1 for c in calls if c.status != "ok")

    by_step_map: dict[str, list[float]] = {}
    by_step_tokens: dict[str, int] = {}
    for c in calls:
        by_step_map.setdefault(c.step, []).append(float(c.duration_ms))
        by_step_tokens[c.step] = by_step_tokens.get(c.step, 0) + int(c.token_count or 0)

    by_step = [
        {
            "step": step,
            "calls": len(vals),
            "p50_ms": round(percentile(vals, 0.5)),
            "p90_ms": round(percentile(vals, 0.9)),
            "tokens": by_step_tokens.get(step, 0),
        }
        for step, vals in sorted(by_step_map.items())
    ]

    tier_counts: dict[str, int] = {}
    for c in calls:
        label = _white_label_tier(c.engine_tier)
        tier_counts[label] = tier_counts.get(label, 0) + 1

    ready_jobs = [j for j in jobs if j.status == "READY" and j.completed_at and j.created_at]
    job_secs = [max(0.0, (j.completed_at - j.created_at).total_seconds()) for j in ready_jobs]

    quiz_scores: list[int] = []
    for doc in docs:
        meta = doc.extra_metadata if isinstance(doc.extra_metadata, dict) else {}
        prog = meta.get("study_progress") if isinstance(meta.get("study_progress"), dict) else {}
        if prog.get("best_quiz_pct") is not None:
            try:
                quiz_scores.append(int(prog["best_quiz_pct"]))
            except (TypeError, ValueError):
                pass

    return {
        "window_days": days,
        "overview": {
            "total_calls": len(calls),
            "ok_calls": ok_calls,
            "error_calls": err_calls,
            "success_rate_pct": round((ok_calls / len(calls)) * 100) if calls else 100,
            "fallback_calls": fallback_count,
            "total_tokens": total_tokens,
            "p50_latency_ms": round(percentile(durations_ms, 0.5)),
            "p90_latency_ms": round(percentile(durations_ms, 0.9)),
            "uploads_ready": len(ready_jobs),
            "uploads_failed": sum(1 for j in jobs if j.status == "FAILED"),
            "upload_p50_sec": round(percentile(job_secs, 0.5), 1),
            "upload_p90_sec": round(percentile(job_secs, 0.9), 1),
            "avg_quiz_pct": round(sum(quiz_scores) / len(quiz_scores)) if quiz_scores else None,
        },
        "by_step": by_step,
        "engine_breakdown": [{"engine": k, "calls": v} for k, v in tier_counts.items()],
        "upload_timings": upload_timings_report() if is_admin else None,
    }


def export_telemetry_csv(
    session: Session,
    *,
    actor_user_id: uuid.UUID,
    is_admin: bool,
    days: int = 30,
) -> str:
    since = datetime.now(timezone.utc) - timedelta(days=max(1, min(90, int(days))))
    stmt = select(AiCallTelemetry).where(AiCallTelemetry.created_at >= since).order_by(AiCallTelemetry.created_at.desc())
    if not is_admin:
        stmt = stmt.where(AiCallTelemetry.actor_user_id == actor_user_id)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Timestamp", "Step", "Engine", "Status", "DurationMs", "Tokens", "FallbackUsed", "ErrorKind"])
    for row in session.scalars(stmt):
        writer.writerow([
            row.created_at.isoformat() if row.created_at else "",
            row.step,
            _white_label_tier(row.engine_tier),
            row.status,
            row.duration_ms,
            row.token_count,
            "yes" if row.fallback_used else "no",
            row.error_kind or "",
        ])
    return buf.getvalue()
