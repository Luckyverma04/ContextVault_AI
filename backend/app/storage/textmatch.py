"""Tiny, dependency-free helpers for matching `--source` text in SQL `LIKE` patterns."""
from __future__ import annotations

LIKE_ESCAPE = "\\"


def escape_like(value: str, escape: str = LIKE_ESCAPE) -> str:
    """Escape `%`, `_` and the escape character itself so `value` matches literally in a LIKE
    pattern (use together with `escape=LIKE_ESCAPE`). Without this, `--source 100%_done` would act
    as a wildcard pattern and `--source _` would match every file."""
    return (
        value.replace(escape, escape + escape)
        .replace("%", escape + "%")
        .replace("_", escape + "_")
    )
