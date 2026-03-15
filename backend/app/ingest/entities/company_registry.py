from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class CompanyRegistry:
    """
    Minimal in-memory registry. In production this can be backed by:
    - a cached file generated from AKShare/other sources
    - a curated dict maintained by the project
    """

    code_to_name: Dict[str, str] = field(default_factory=dict)
    name_to_code: Dict[str, str] = field(default_factory=dict)
    industries_by_code: Dict[str, List[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name_to_code and self.code_to_name:
            self.name_to_code = {v: k for k, v in self.code_to_name.items() if v}

    def lookup_name(self, code: str) -> Optional[str]:
        return self.code_to_name.get(code)

    def lookup_code(self, name: str) -> Optional[str]:
        return self.name_to_code.get(name)

    def industries(self, code: str) -> List[str]:
        return list(self.industries_by_code.get(code, []))


def load_company_registry_from_json(path: str | Path) -> CompanyRegistry:
    """
    Load a minimal company registry from a curated JSON file.

    Expected schema (flexible):
    - {"items": [{"code": "600519", "name": "贵州茅台"}, ...]}
    - or a plain list of such dict items
    """
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))

    items = obj.get("items") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("Invalid company list JSON: expected {'items': [...]} or a list")

    code_to_name: Dict[str, str] = {}
    # Keep names even when code is missing/unlisted so entity extraction can still
    # recognize the company name and attach it to `mentioned_aliases`.
    name_to_code: Dict[str, str] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        code = str(it.get("code") or "").strip()
        name = str(it.get("name") or "").strip()
        if not name:
            continue
        if code:
            code_to_name[code] = name
        # Preserve the original code string even if it's not an A-share 6-digit code.
        # (e.g. HK/US tickers are still useful for name matching in extraction.)
        name_to_code[name] = code

    return CompanyRegistry(code_to_name=code_to_name, name_to_code=name_to_code)
