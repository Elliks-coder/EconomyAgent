from __future__ import annotations

import re
from functools import lru_cache
from typing import List

import jieba
from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def normalize_for_bm25(text: str) -> str:
    """
    Normalize text into whitespace-separated tokens for BM25 sparse embeddings.

    Notes:
    - For Chinese, we segment with jieba then join with spaces.
    - For non-CJK, we lowercase and collapse whitespace.
    """
    t = str(text or "").strip()
    if not t:
        return ""

    if _CJK_RE.search(t):
        toks = [x.strip() for x in jieba.cut(t, cut_all=False) if x and x.strip()]
        return " ".join(toks)

    return " ".join(t.lower().split())


@lru_cache(maxsize=1)
def _bm25_model() -> SparseTextEmbedding:
    # FastEmbed provides a lightweight BM25 sparse embedding model compatible with Qdrant sparse vectors.
    return SparseTextEmbedding(model_name="Qdrant/bm25")


def bm25_embed_texts(texts: List[str]) -> List[SparseVector]:
    """
    Convert texts into Qdrant SparseVector(s) via FastEmbed BM25.
    """
    if not texts:
        return []

    normed = [normalize_for_bm25(t) for t in texts]
    out: List[SparseVector] = []
    for emb in _bm25_model().embed(normed):
        # FastEmbed yields SparseEmbedding with numpy types; cast to plain Python lists for Qdrant client.
        out.append(SparseVector(indices=list(emb.indices), values=list(emb.values)))
    return out

