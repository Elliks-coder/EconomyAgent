from __future__ import annotations

import datetime as dt
import logging
import math
from collections import defaultdict
from typing import Dict, List, Tuple

from app.core.config import settings
from app.graph.state import RetrievedContext

logger = logging.getLogger(__name__)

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


def _parse_iso_date(value: str | None) -> dt.date | None:
    s = str(value or "").strip()
    if not s:
        return None

    # Fast-path: YYYY-MM-DD
    if len(s) == 10:
        try:
            return dt.date.fromisoformat(s)
        except Exception:
            return None

    # Best-effort: datetime ISO strings
    try:
        # Allow Zulu times.
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return dt.datetime.fromisoformat(s).date()
    except Exception:
        return None


def _decay_factor(published_at: str | None) -> float:
    lam = float(getattr(settings, "RERANK_TIME_DECAY_LAMBDA", 0.0) or 0.0)
    if lam <= 0:
        return 1.0

    today = _parse_iso_date(getattr(settings, "RERANK_TIME_DECAY_TODAY", None)) or dt.date.today()
    d = _parse_iso_date(published_at)
    if d is None:
        return 1.0

    age_days = (today - d).days
    if age_days < 0:
        age_days = 0

    return float(math.exp(-lam * float(age_days)))


def _cross_encoder_scores(query: str, docs: list[str]) -> list[float]:
    """
    A thin wrapper so tests can monkeypatch scoring without importing heavy deps.
    """
    from app.utils.cross_encoder import score_pairs

    return score_pairs(
        query=query,
        docs=docs,
        model_name=settings.CROSS_ENCODER_MODEL,
        batch_size=int(settings.CROSS_ENCODER_BATCH_SIZE),
        max_length=int(settings.CROSS_ENCODER_MAX_LENGTH),
    )


def rerank_contexts(contexts: List[RetrievedContext], query: str) -> List[RetrievedContext]:
    """
    Late-fusion reranking for deep research:

    1) Global RRF across retrieval sources (dense/bm25/web/graph/fin_api).
       - Tool scores are not calibrated, so RRF is used as a robust coarse fuser.
    2) Cross-Encoder rerank on top-N RRF candidates (optional).
    3) Apply time decay: Final = S * exp(-lambda * age_days).
    4) Return final Top-K contexts for the writer prompt.
    """
    q = (query or "").strip()
    if not contexts:
        return []

    # --- Stage 1: RRF fusion (coarse) ---
    grouped: Dict[str, List[Tuple[int, RetrievedContext]]] = defaultdict(list)
    for i, ctx in enumerate(contexts):
        grouped[_group_key(ctx.source)].append((i, ctx))

    k = 60.0
    fused_scores: Dict[str, float] = defaultdict(float)
    rep_ctx: Dict[str, RetrievedContext] = {}
    rep_meta: Dict[str, Tuple[Tuple[int], float, int]] = {}

    for _, items in grouped.items():
        items_sorted = sorted(items, key=lambda t: (-float(t[1].score or 0.0), t[0]))
        for rank, (orig_idx, ctx) in enumerate(items_sorted, start=1):
            key = _canonical_key(ctx.source)
            fused_scores[key] += 1.0 / (k + float(rank))

            meta = (_rep_preference(ctx.source), -float(ctx.score or 0.0), int(orig_idx))
            if key not in rep_meta or meta < rep_meta[key]:
                rep_meta[key] = meta
                rep_ctx[key] = ctx

    rrf_ranked: list[RetrievedContext] = []
    for key, ctx in rep_ctx.items():
        rrf_ranked.append(
            RetrievedContext(
                content=ctx.content,
                source=ctx.source,
                score=float(fused_scores.get(key, 0.0)),
                published_at=getattr(ctx, "published_at", None),
            )
        )

    rrf_ranked.sort(key=lambda c: (-float(c.score or 0.0), str(c.source)))

    # --- Stage 2: Cross-Encoder rerank (fine, optional) ---
    final_top_n = max(1, int(getattr(settings, "FINAL_CONTEXT_TOP_N", 5) or 5))
    candidate_n = int(getattr(settings, "RERANK_CANDIDATES_N", 50) or 50)
    candidate_n = max(final_top_n, candidate_n)

    candidates = rrf_ranked[:candidate_n]
    rrf_score_by_source = {c.source: float(c.score or 0.0) for c in candidates}

    use_cross_encoder = bool(getattr(settings, "CROSS_ENCODER_ENABLED", False)) and bool(q)
    ce_scores: list[float] | None = None
    if use_cross_encoder and candidates:
        try:
            ce_scores = _cross_encoder_scores(q, [c.content for c in candidates])
            if len(ce_scores) != len(candidates):
                logger.warning(
                    "Cross-Encoder returned %s scores for %s candidates; falling back to RRF-only.",
                    len(ce_scores),
                    len(candidates),
                )
                ce_scores = None
        except Exception as e:
            # Keep the whole agent resilient; fall back to RRF-only if the local
            # reranker model isn't available.
            logger.warning("Cross-Encoder rerank failed; falling back to RRF-only: %s", e)
            ce_scores = None

    # --- Stage 3: time decay + final sort ---
    final: list[RetrievedContext] = []
    for i, ctx in enumerate(candidates):
        base = float(ctx.score or 0.0)
        if ce_scores is not None:
            base = float(ce_scores[i])
        final_score = base * _decay_factor(getattr(ctx, "published_at", None))
        final.append(
            RetrievedContext(
                content=ctx.content,
                source=ctx.source,
                score=float(final_score),
                published_at=getattr(ctx, "published_at", None),
            )
        )

    # Tie-break by RRF to keep deterministic output when CE scores are close.
    final.sort(
        key=lambda c: (
            -float(c.score or 0.0),
            -float(rrf_score_by_source.get(c.source, 0.0)),
            str(c.source),
        )
    )
    return final[:final_top_n]
