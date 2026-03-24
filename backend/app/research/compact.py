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

WORKER_COMPACT_SCHEMA_KEYS = [
    "summary",
    "confidence",
    "open_questions",
    "evidence_ids",
    "key_findings",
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


def _string_list(value: Any) -> list[str]:
    if isinstance(value, (str, bytes)):
        value = [value]
    out: list[str] = []
    for item in _as_list(value):
        text = str(item or "").strip()
        if text:
            out.append(text)
    return out


def _confidence(value: Any) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, numeric))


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


def build_worker_compact_prompt(
    *,
    worker_name: str,
    sub_query: str,
    done_condition: str,
    constraints: list[str],
    allowed_tools: list[str],
    raw_evidence: list[dict[str, Any]],
    reflection: Mapping[str, Any] | None,
) -> str:
    return f"""
You are the worker compacting model for a financial deep-research system.
Your only job is to compress the worker result into a high-signal JSON object for the manager.
Do NOT write a full report. Do NOT invent facts. Do NOT add source ids that are not present in the evidence list.

Worker contract:
- worker_name: {worker_name}
- sub_query: {sub_query}
- done_condition: {done_condition or "None"}
- constraints: {json.dumps(constraints, ensure_ascii=False)}
- allowed_tools: {json.dumps(allowed_tools, ensure_ascii=False)}

Raw evidence:
{json.dumps(raw_evidence, ensure_ascii=False, indent=2)}

Final reflection:
{json.dumps(dict(reflection or {}), ensure_ascii=False, indent=2)}

Quality bar:
1. `summary` must answer the sub-query directly and mention any unresolved gaps.
2. `confidence` should reflect evidence sufficiency and reliability, between 0 and 1.
3. `open_questions` should only include material unanswered questions.
4. `evidence_ids` must be a subset of the provided evidence `source` values.
5. `key_findings` must contain concise, evidence-grounded findings only.
6. Prefer dense, analyst-style wording over generic agent wording.
7. If the reflection says the task is incomplete or failed, the summary must say what is still missing.
8. If multiple evidence items say the same thing, merge them into one sharper finding instead of repeating them.

Return STRICT JSON with exactly these keys:
{json.dumps(WORKER_COMPACT_SCHEMA_KEYS, ensure_ascii=False)}
"""


def extract_worker_compact(
    *,
    worker_name: str,
    sub_query: str,
    done_condition: str,
    constraints: list[str],
    allowed_tools: list[str],
    raw_evidence: list[dict[str, Any]],
    reflection: Mapping[str, Any] | None,
    llm: Any | None = None,
) -> dict[str, Any]:
    compact_llm = llm or get_compact_llm()
    prompt = build_worker_compact_prompt(
        worker_name=worker_name,
        sub_query=sub_query,
        done_condition=done_condition,
        constraints=constraints,
        allowed_tools=allowed_tools,
        raw_evidence=raw_evidence,
        reflection=reflection,
    )
    raw = compact_llm.invoke(prompt)
    parsed = raw if isinstance(raw, dict) else _jsonish_loads(_to_text(raw))
    known_sources = {str(item.get("source") or "").strip() for item in raw_evidence if str(item.get("source") or "").strip()}
    evidence_ids = [source for source in _string_list(parsed.get("evidence_ids")) if source in known_sources]
    return {
        "summary": str(parsed.get("summary") or "").strip(),
        "confidence": _confidence(parsed.get("confidence")),
        "open_questions": _string_list(parsed.get("open_questions")),
        "evidence_ids": evidence_ids,
        "key_findings": _string_list(parsed.get("key_findings")),
    }
