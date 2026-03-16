from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from app.graph.state import RetrievedContext


def _group_key(source: str) -> str:
    s = str(source or "").strip()
    sl = s.lower()

    if s.startswith("qdrant:dense:"):
        return "qdrant_dense"
    if s.startswith("qdrant:bm25:"):
        return "qdrant_bm25"
    if s.startswith("graph:") or s.startswith("neo4j:"):
        return "graph"
    if s.startswith("web:") or sl.startswith("http://") or sl.startswith("https://"):
        return "web"
    if s.startswith("fin_api:") or sl.startswith("yfinance api"):
        return "fin_api"
    return "other"


def _canonical_key(source: str) -> str:
    """
    Derive a cross-list dedup key so the same document can be fused across sources.
    """
    s = str(source or "").strip()
    if s.startswith("qdrant:"):
        # qdrant:<mode>:<collection>:<point_id> -> qdrant:<collection>:<point_id>
        parts = s.split(":")
        if len(parts) >= 4 and parts[1] in {"dense", "bm25"}:
            return f"qdrant:{parts[2]}:{':'.join(parts[3:])}"
        return s

    if s.startswith("web:"):
        return s[len("web:") :]
    if s.startswith("graph:"):
        return s[len("graph:") :]

    return s


def _rep_preference(source: str) -> Tuple[int]:
    s = str(source or "").strip()
    if s.startswith("qdrant:dense:"):
        return (0,)
    if s.startswith("qdrant:bm25:"):
        return (1,)
    return (2,)


def rerank_contexts(contexts: List[RetrievedContext], query: str) -> List[RetrievedContext]:
    """
    Global fusion across retrieval sources using Reciprocal Rank Fusion (RRF).

    Why RRF:
    - Tool scores are not calibrated (web, graph, fin_api, dense, bm25).
    - We want late fusion after all sources return results.
    """
    _ = query  # reserved for future learned re-rankers
    if not contexts:
        return []

    # 1) Group by retrieval source family (dense/bm25/web/graph/fin_api/other)
    grouped: Dict[str, List[Tuple[int, RetrievedContext]]] = defaultdict(list)
    for i, ctx in enumerate(contexts):
        grouped[_group_key(ctx.source)].append((i, ctx))

    # 2) Per-group ranking uses the tool-provided score as an internal heuristic only
    k = 60.0
    fused_scores: Dict[str, float] = defaultdict(float)
    rep_ctx: Dict[str, RetrievedContext] = {}
    rep_meta: Dict[str, Tuple[Tuple[int], float, int]] = {}

    for _, items in grouped.items():
        items_sorted = sorted(items, key=lambda t: (-float(t[1].score or 0.0), t[0]))
        for rank, (orig_idx, ctx) in enumerate(items_sorted, start=1):
            key = _canonical_key(ctx.source)
            fused_scores[key] += 1.0 / (k + float(rank))

            # Select one representative context for the canonical key.
            # Prefer qdrant dense over bm25 when both exist.
            meta = (_rep_preference(ctx.source), -float(ctx.score or 0.0), int(orig_idx))
            if key not in rep_meta or meta < rep_meta[key]:
                rep_meta[key] = meta
                rep_ctx[key] = ctx

    # 3) Emit fused list, score = RRF score, top 10
    out: List[RetrievedContext] = []
    for key, ctx in rep_ctx.items():
        out.append(
            RetrievedContext(
                content=ctx.content,
                source=ctx.source,
                score=float(fused_scores.get(key, 0.0)),
            )
        )

    out.sort(key=lambda c: (-float(c.score or 0.0), str(c.source)))
    return out[:10]
