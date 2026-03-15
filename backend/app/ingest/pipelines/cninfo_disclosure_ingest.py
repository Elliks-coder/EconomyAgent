from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from app.ingest.sources.cninfo_disclosure import CninfoDisclosureItem


# Heuristic title scoring to prioritize "strategic" disclosures for coldstart.
# This is intentionally lightweight and deterministic.
_POSITIVE_KEYWORDS: list[tuple[str, int]] = [
    ("战略合作", 12),
    ("合作协议", 9),
    ("战略", 8),
    ("对外投资", 10),
    ("投资", 6),
    ("重大投资", 10),
    ("项目", 4),
    ("募投", 8),
    ("募投项目", 10),
    ("签署", 4),
    ("协议", 3),
    ("董事会", 6),
    ("股东大会", 5),
    ("决议", 5),
    ("收购", 8),
    ("出售", 4),
    ("增资", 5),
    ("回购", 5),
    ("子公司", 4),
    ("成立", 3),
    ("产能", 5),
    ("基地", 4),
    ("工厂", 4),
    ("研发", 3),
]

_NEGATIVE_KEYWORDS: list[tuple[str, int]] = [
    ("证券变动月报表", -20),
    ("月报表", -12),
    ("产销快报", -2),
]


def score_disclosure_title(title: str) -> int:
    """
    Returns an integer score for ranking disclosure titles.
    Higher score means "more strategic / more likely useful for demo analysis".
    """
    t = "" if title is None else str(title)
    score = 0
    for k, w in _POSITIVE_KEYWORDS:
        if k and k in t:
            score += int(w)
    for k, w in _NEGATIVE_KEYWORDS:
        if k and k in t:
            score += int(w)
    return int(score)


def _sort_key(it: CninfoDisclosureItem) -> Tuple[int, dt.datetime]:
    return (score_disclosure_title(it.title), it.announcement_time)


def select_coldstart_disclosures(
    items: Iterable[CninfoDisclosureItem],
    *,
    per_company_limit: int = 20,
    global_limit: int = 800,
    special_limits: Optional[Dict[str, int]] = None,
) -> List[CninfoDisclosureItem]:
    """
    Select disclosures for coldstart ingestion.

    Rules:
    - cap each company by `per_company_limit`
    - override caps for certain companies via `special_limits` (e.g. BYD 002594 -> 200)
    - then apply `global_limit`
    - within caps: prioritize strategic titles (keyword scoring) and recency
    """
    special_limits = dict(special_limits or {})
    special_codes = set(special_limits.keys())

    by_code: dict[str, list[CninfoDisclosureItem]] = defaultdict(list)
    for it in items:
        if not it or not it.announcement_id:
            continue
        by_code[str(it.stock_code)].append(it)

    per_company_selected: list[CninfoDisclosureItem] = []
    for code, rows in by_code.items():
        cap = int(special_limits.get(code, per_company_limit) or 0)
        if cap <= 0:
            continue
        rows_sorted = sorted(rows, key=_sort_key, reverse=True)
        per_company_selected.extend(rows_sorted[:cap])

    # Deduplicate by announcement_id, keep best-scored one (should be unique anyway).
    best_by_id: dict[str, CninfoDisclosureItem] = {}
    for it in per_company_selected:
        prev = best_by_id.get(it.announcement_id)
        if not prev or _sort_key(it) > _sort_key(prev):
            best_by_id[it.announcement_id] = it
    per_company_selected = list(best_by_id.values())

    # Apply global cap, always preferring "special" companies first (demo focus).
    if global_limit and int(global_limit) > 0:
        cap = int(global_limit)
        if len(per_company_selected) > cap:
            special_rows = [it for it in per_company_selected if it.stock_code in special_codes]
            other_rows = [it for it in per_company_selected if it.stock_code not in special_codes]
            special_rows.sort(key=_sort_key, reverse=True)
            other_rows.sort(key=_sort_key, reverse=True)
            per_company_selected = (special_rows + other_rows)[:cap]

    per_company_selected.sort(key=_sort_key, reverse=True)
    return per_company_selected

