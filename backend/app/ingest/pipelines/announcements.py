from __future__ import annotations

import datetime as dt
from typing import Iterable, List

from app.ingest.sources.eastmoney_announcements import NoticeListItem


def _parse_display_time(value: str) -> dt.datetime:
    """
    Eastmoney returns display_time like: "2026-03-13 23:00:07:296"
    We parse up to seconds; ms precision is not required for ordering.
    """
    v = (value or "").strip()
    if not v:
        return dt.datetime.min
    # Keep "YYYY-MM-DD HH:MM:SS"
    base = v[:19]
    try:
        return dt.datetime.strptime(base, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return dt.datetime.min


def select_notices(items: Iterable[NoticeListItem], *, max_items: int) -> List[NoticeListItem]:
    """
    Deduplicate by art_code, keep the most recent per art_code, then sort desc and limit.
    """
    best_by_id: dict[str, NoticeListItem] = {}
    for it in items:
        if not it or not it.art_code:
            continue
        prev = best_by_id.get(it.art_code)
        if not prev:
            best_by_id[it.art_code] = it
            continue
        if _parse_display_time(it.display_time_raw) > _parse_display_time(prev.display_time_raw):
            best_by_id[it.art_code] = it

    uniq = list(best_by_id.values())
    uniq.sort(key=lambda x: _parse_display_time(x.display_time_raw), reverse=True)
    if max_items and max_items > 0:
        return uniq[: int(max_items)]
    return uniq

