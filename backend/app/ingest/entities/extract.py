from __future__ import annotations

import re
from typing import Dict, List, Optional

from app.ingest.entities.company_registry import CompanyRegistry


_CODE_RE = re.compile(r"(?<!\d)(?P<code>\d{6})(?!\d)")
_TICKER_RE = re.compile(r"(?<!\d)(?P<code>\d{6})\.(?P<ex>SZ|SH|BJ)\b", re.IGNORECASE)


def _is_plausible_a_share_code(code: str) -> bool:
    return bool(code) and len(code) == 6 and code.isdigit() and code[0] in {"0", "3", "6", "8"}


def extract_entities(text: str, *, registry: Optional[CompanyRegistry] = None) -> Dict[str, List[str]]:
    """
    Extracts entity metadata for Qdrant payload.
    - company_codes: inferred stock codes (6-digit) from text
    - company_names: normalized names when registry mapping exists
    - mentioned_aliases: raw mentions in text (codes/tickers/names)
    - industries: optional, from registry
    """
    registry = registry or CompanyRegistry()
    text = "" if text is None else str(text)

    mentioned_aliases: List[str] = []

    def add_alias(v: str) -> None:
        v = (v or "").strip()
        if v and v not in mentioned_aliases:
            mentioned_aliases.append(v)

    # Prefer ticker-style matches first to preserve intent.
    codes_ordered: List[str] = []
    seen_codes = set()

    for m in _TICKER_RE.finditer(text):
        code = m.group("code")
        if _is_plausible_a_share_code(code) and code not in seen_codes:
            codes_ordered.append(code)
            seen_codes.add(code)
        add_alias(m.group(0))

    for m in _CODE_RE.finditer(text):
        code = m.group("code")
        if _is_plausible_a_share_code(code) and code not in seen_codes:
            codes_ordered.append(code)
            seen_codes.add(code)
        add_alias(code)

    # Registry-based name lookup
    company_names: List[str] = []
    for code in codes_ordered:
        name = registry.lookup_name(code)
        if name:
            if name not in company_names:
                company_names.append(name)
            add_alias(name)

    # Name scan fallback (dictionary mode): if a known name appears, attach its code.
    for name, code in (registry.name_to_code or {}).items():
        if not name or name not in text:
            continue
        add_alias(name)
        if _is_plausible_a_share_code(code) and code not in seen_codes:
            codes_ordered.append(code)
            seen_codes.add(code)
            mapped = registry.lookup_name(code)
            if mapped and mapped not in company_names:
                company_names.append(mapped)

    industries: List[str] = []
    for code in codes_ordered:
        for ind in registry.industries(code):
            if ind and ind not in industries:
                industries.append(ind)

    return {
        "company_codes": codes_ordered,
        "company_names": company_names,
        "mentioned_aliases": mentioned_aliases,
        "industries": industries,
    }

