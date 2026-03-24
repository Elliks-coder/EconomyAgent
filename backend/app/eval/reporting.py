from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def _mean(xs: Iterable[float]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def merge_scores_into_samples(samples: list[dict[str, Any]], scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, s in enumerate(samples or []):
        row = dict(s)
        if i < len(scores or []):
            row["ragas"] = dict(scores[i] or {})
        out.append(row)
    return out


def build_summary(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns a simple summary: mean per metric + sample count.
    """
    keys: set[str] = set()
    for s in scores or []:
        if isinstance(s, dict):
            keys.update([k for k in s.keys() if isinstance(k, str)])

    means: dict[str, float | None] = {}
    for k in sorted(keys):
        vals = []
        for s in scores or []:
            if not isinstance(s, dict):
                continue
            v = s.get(k)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        means[k] = _mean(vals)

    return {
        "num_samples": int(len(scores or [])),
        "means": means,
    }


def summary_to_markdown(summary: dict[str, Any]) -> str:
    means = (summary or {}).get("means") or {}
    lines: list[str] = ["# RAGAS Evaluation Summary", ""]
    lines.append(f"- Samples: {summary.get('num_samples', 0)}")
    lines.append("")
    lines.append("| Metric | Mean |")
    lines.append("| --- | --- |")
    for k, v in (means or {}).items():
        if v is None:
            v_txt = ""
        else:
            v_txt = f"{float(v):.4f}"
        lines.append(f"| {k} | {v_txt} |")
    lines.append("")
    return "\n".join(lines)

