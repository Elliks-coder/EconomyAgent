from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def _iter_jsonl_lines(path: Path) -> Iterable[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line:
            continue
        if line.startswith("#"):
            continue
        yield json.loads(line)


def load_questions_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """
    Loads a questions dataset from JSONL.

    Expected schema (minimal):
      {"id": "...", "question": "...", "metadata": {...}}
    """
    p = Path(path)
    out: list[dict[str, Any]] = []
    for obj in _iter_jsonl_lines(p):
        if not isinstance(obj, dict):
            continue
        qid = str(obj.get("id") or "").strip()
        question = str(obj.get("question") or "").strip()
        if not qid or not question:
            continue
        meta = obj.get("metadata")
        if meta is not None and not isinstance(meta, dict):
            meta = {"_raw": meta}
        out.append({"id": qid, "question": question, "metadata": meta or {}})
    return out


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = "\n".join(json.dumps(r, ensure_ascii=False) for r in (rows or []))
    p.write_text(data + ("\n" if data else ""), encoding="utf-8")


def load_jsonl(path: str | Path) -> list[Any]:
    p = Path(path)
    return list(_iter_jsonl_lines(p))
