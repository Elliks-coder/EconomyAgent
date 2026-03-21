from __future__ import annotations

import json
import re
from typing import Any, Mapping

from app.core.llm import get_compact_llm

_JSON_RE = re.compile(r"\{.*\}", re.S)

COMPACT_SCHEMA_KEYS = [
    "task_goal",
    "done_condition",
    "constraints",
    "confirmed_facts",
    "assumptions",
    "decisions",
    "failed_attempts",
    "open_questions",
    "progress",
    "next_steps",
    "artifacts",
    "evidence_refs",
]


def _to_text(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        return json.dumps(response, ensure_ascii=False)
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    return str(response)


def _jsonish_loads(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        match = _JSON_RE.search(raw)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}
    return {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _merge_lists(previous: list[Any], update: list[Any]) -> list[Any]:
    if update == []:
        return []
    merged: list[Any] = []
    seen: set[str] = set()
    for item in list(previous) + list(update):
        key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def merge_compact_update(previous_compact: Mapping[str, Any] | None, update: Mapping[str, Any] | None) -> dict[str, Any]:
    previous = dict(previous_compact or {})
    patch = dict(update or {})
    merged: dict[str, Any] = dict(previous)
    for key in COMPACT_SCHEMA_KEYS:
        if key not in patch:
            if key not in merged:
                merged[key] = [] if key not in {"task_goal", "done_condition"} else ""
            continue
        value = patch.get(key)
        if isinstance(value, list):
            merged[key] = _merge_lists(_as_list(previous.get(key)), value)
        elif isinstance(value, dict):
            current = dict(previous.get(key) or {})
            current.update(value)
            merged[key] = current
        elif isinstance(value, str):
            merged[key] = value if value.strip() else previous.get(key, "" if key in {"task_goal", "done_condition"} else [])
        elif value is None:
            merged[key] = previous.get(key, "" if key in {"task_goal", "done_condition"} else [])
        else:
            merged[key] = value

    for key, value in patch.items():
        if key not in COMPACT_SCHEMA_KEYS:
            merged[key] = value

    for key in COMPACT_SCHEMA_KEYS:
        if key not in merged:
            merged[key] = [] if key not in {"task_goal", "done_condition"} else ""
    return merged


def build_incremental_compact_prompt(
    *,
    previous_compact: Mapping[str, Any] | None,
    current_context_window: Mapping[str, Any] | None,
    compact_kind: str,
) -> str:
    return f"""
You are the {compact_kind} compacting model for a deep research agent.
Update the JSON state incrementally instead of rewriting it from scratch.

Previous compact:
{json.dumps(dict(previous_compact or {}), ensure_ascii=False, indent=2)}

Current context window:
{json.dumps(dict(current_context_window or {}), ensure_ascii=False, indent=2)}

Return STRICT JSON using these keys:
{json.dumps(COMPACT_SCHEMA_KEYS, ensure_ascii=False)}
"""


def incremental_compact(
    *,
    previous_compact: Mapping[str, Any] | None,
    current_context_window: Mapping[str, Any] | None,
    llm: Any | None = None,
    compact_kind: str = "manager",
) -> dict[str, Any]:
    compact_llm = llm or get_compact_llm()
    prompt = build_incremental_compact_prompt(
        previous_compact=previous_compact,
        current_context_window=current_context_window,
        compact_kind=compact_kind,
    )
    raw = compact_llm.invoke(prompt)
    update = raw if isinstance(raw, dict) else _jsonish_loads(_to_text(raw))
    return merge_compact_update(previous_compact, update)
