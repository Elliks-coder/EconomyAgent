from __future__ import annotations

import html
import re
from typing import Any

import requests

from app.core.config import settings
from app.tools.web_search import search_web

_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_ARTICLE_RE = re.compile(r"<article[^>]*>(.*?)</article>", re.I | re.S)
_BODY_RE = re.compile(r"<body[^>]*>(.*?)</body>", re.I | re.S)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", re.I | re.S)
_META_PUBLISHED_PATTERNS = [
    re.compile(
        r'<meta[^>]+(?:property|name)=["\'](?:article:published_time|og:published_time|publishdate|pubdate|date)["\'][^>]+content=["\']([^"\']+)["\']',
        re.I,
    ),
    re.compile(
        r'<time[^>]+datetime=["\']([^"\']+)["\']',
        re.I,
    ),
]
_SKIP_SUFFIXES = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".zip", ".doc", ".docx", ".xls", ".xlsx")


def _extract_title(raw_html: str) -> str:
    match = _TITLE_RE.search(raw_html or "")
    if not match:
        return ""
    return _normalize_text(match.group(1))


def _extract_published_at(raw_html: str) -> str | None:
    for pattern in _META_PUBLISHED_PATTERNS:
        match = pattern.search(raw_html or "")
        if match:
            value = _normalize_text(match.group(1))
            if value:
                return value
    return None


def _normalize_text(value: str) -> str:
    text = html.unescape(str(value or ""))
    text = _TAG_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _extract_main_html(raw_html: str) -> str:
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw_html or "")
    for pattern in (_ARTICLE_RE, _BODY_RE):
        match = pattern.search(cleaned)
        if match:
            return match.group(1)
    return cleaned


def _extract_main_text(raw_html: str, *, max_chars: int) -> str:
    main_html = _extract_main_html(raw_html)
    text = _normalize_text(main_html)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def fetch_webpage(url: str, *, timeout: int | None = None) -> dict[str, Any] | None:
    target = str(url or "").strip()
    if not target:
        return None
    response = requests.get(
        target,
        headers={"User-Agent": settings.CRAWLER_USER_AGENT},
        timeout=timeout or int(settings.CRAWLER_FETCH_TIMEOUT_SECONDS or 10),
    )
    response.raise_for_status()
    raw_html = response.text or ""
    return {
        "title": _extract_title(raw_html),
        "published_at": _extract_published_at(raw_html),
        "content": _extract_main_text(raw_html, max_chars=int(settings.CRAWLER_MAX_CONTENT_CHARS or 4000)),
    }


def crawl_web(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    q = str(query or "").strip()
    if not q:
        return []

    capped_results = min(int(max_results or 3), int(settings.CRAWLER_MAX_FETCHES_PER_QUERY or 2))
    candidates = search_web(q, max_results=max(capped_results, 1))
    crawled: list[dict[str, Any]] = []
    seen_sources: set[str] = set()

    for item in candidates or []:
        url = str(item.get("url") or item.get("source") or "").strip()
        if not url or url in seen_sources:
            continue
        if url.lower().split("?", 1)[0].endswith(_SKIP_SUFFIXES):
            continue
        seen_sources.add(url)
        try:
            page = fetch_webpage(url)
        except requests.exceptions.SSLError as exc:
            print(f"Skipping crawl for '{url}' due to invalid TLS certificate: {exc}")
            continue
        except Exception as exc:
            print(f"Error crawling '{url}' for query '{q}': {exc}")
            continue
        if not page:
            continue
        content_parts = []
        title = str(page.get("title") or "").strip()
        body = str(page.get("content") or "").strip()
        if title:
            content_parts.append(f"Title: {title}")
        if body:
            content_parts.append(body)
        content = "\n\n".join(content_parts).strip()
        if not content:
            continue
        crawled.append(
            {
                "content": content,
                "source": url,
                "score": float(item.get("score") or 0.75),
                "published_at": page.get("published_at") or item.get("published_date") or item.get("published_at") or item.get("date"),
            }
        )
    return crawled
