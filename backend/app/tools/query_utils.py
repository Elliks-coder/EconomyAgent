from __future__ import annotations

import re
from typing import Iterable

DEFAULT_WEB_QUERY_MAX_CHARS = 400

_WHITESPACE_RE = re.compile(r"\s+")
_FRAGMENT_SPLIT_RE = re.compile(r"[\n\r]+|[；;]+|[，,、]+")
_LEADING_LABEL_RE = re.compile(
    r"^(?:补充关注点|关注点|关键词|关键字|focus|extra focus|missing aspects?)\s*[:：-]\s*",
    re.I,
)


def normalize_search_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", str(value or "")).strip()


def truncate_search_text(value: str, *, max_chars: int) -> str:
    text = normalize_search_text(value)
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[:max_chars]
    return text[: max_chars - 1].rstrip() + "…"


def split_search_fragments(value: str) -> list[str]:
    text = normalize_search_text(value)
    if not text:
        return []

    fragments: list[str] = []
    for part in _FRAGMENT_SPLIT_RE.split(text):
        cleaned = _LEADING_LABEL_RE.sub("", part).strip(" ：:;；,，、-")
        cleaned = normalize_search_text(cleaned)
        if cleaned:
            fragments.append(cleaned)
    return fragments or [text]


def compact_focus_items(
    values: Iterable[str] | None,
    *,
    max_items: int = 3,
    item_max_chars: int = 72,
) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()

    for value in values or []:
        for fragment in split_search_fragments(value):
            compacted = truncate_search_text(fragment, max_chars=item_max_chars)
            if not compacted:
                continue
            key = compacted.casefold()
            if key in seen:
                continue
            seen.add(key)
            items.append(compacted)
            if len(items) >= max(1, int(max_items)):
                return items
    return items


def compact_search_query(
    base_query: str,
    *,
    focus: Iterable[str] | None = None,
    max_chars: int = DEFAULT_WEB_QUERY_MAX_CHARS,
    max_focus_items: int = 3,
    max_base_fragments: int = 3,
    base_item_max_chars: int | None = None,
    focus_item_max_chars: int = 72,
) -> str:
    base_limit = int(base_item_max_chars or min(max_chars, max(120, focus_item_max_chars * 2)))
    parts: list[str] = []
    seen: set[str] = set()

    for fragment in compact_focus_items([base_query], max_items=max(1, int(max_base_fragments)), item_max_chars=base_limit):
        key = fragment.casefold()
        if key in seen:
            continue
        seen.add(key)
        parts.append(fragment)

    for fragment in compact_focus_items(focus, max_items=max_focus_items, item_max_chars=focus_item_max_chars):
        key = fragment.casefold()
        if key in seen:
            continue
        seen.add(key)
        parts.append(fragment)

    if not parts:
        return truncate_search_text(base_query, max_chars=max_chars)

    query = ""
    for part in parts:
        candidate = f"{query}；{part}" if query else part
        if len(candidate) <= max_chars:
            query = candidate
            continue
        remaining = max_chars - len(query) - (1 if query else 0)
        if not query:
            return truncate_search_text(part, max_chars=max_chars)
        if remaining > 12:
            query = f"{query}；{truncate_search_text(part, max_chars=remaining)}"
        break

    return truncate_search_text(query or base_query, max_chars=max_chars)
