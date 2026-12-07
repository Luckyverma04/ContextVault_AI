"""Shared prompt and JSON parsing utilities with no provider dependencies."""
from __future__ import annotations

import json
import re

_SYSTEM_RULE_BLOCK = re.compile(r"<system_rules>\s*(.*?)\s*</system_rules>\s*", re.DOTALL)


def split_system_prompt(prompt: str) -> tuple[str | None, str]:
    """Separate `<system_rules>...</system_rules>` from the user/context payload when present."""
    match = _SYSTEM_RULE_BLOCK.search(prompt)
    if not match:
        return None, prompt
    system_text = match.group(1).strip()
    user_text = (prompt[: match.start()] + prompt[match.end() :]).strip()
    return system_text, user_text


def parse_json_response(raw: str, provider_name: str, error_cls: type[Exception]) -> dict:
    """Parse a JSON object from an LLM response, stripping optional markdown fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise error_cls(f"{provider_name} did not return valid JSON.") from None
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except ValueError as exc:
            raise error_cls(f"{provider_name} returned malformed JSON.") from exc
    if not isinstance(parsed, dict):
        raise error_cls(f"{provider_name} JSON output must be a JSON object.")
    return parsed
