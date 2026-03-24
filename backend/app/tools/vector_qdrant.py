from __future__ import annotations

from typing import Any, Dict, List
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from app.core.config import settings
from app.tools.bm25_sparse import bm25_embed_texts
from app.tools.embeddings import embed_query, embed_texts

from app.ingest.entities.company_registry import CompanyRegistry, load_company_registry_from_json
from app.ingest.entities.extract import extract_entities


DEMO_DOCS: list[dict[str, str]] = [
    {
        "id": "demo-catl",
        "title": "CATL (宁德时代) overview",
        "text": "宁德时代(CATL)是全球领先的动力电池供应商，业务覆盖动力电池、储能电池及相关产业链。",
    },
    {
        "id": "demo-tesla",
        "title": "Tesla EV supply chain note",
        "text": "Tesla is a major EV manufacturer. Its battery supply chain includes multiple cell suppliers across regions.",
    },
    {
        "id": "demo-byd",
        "title": "BYD competitiveness note",
        "text": "比亚迪(BYD)在新能源汽车与电池领域具备垂直整合优势，与多家车企存在竞争与合作关系。",
    },
    {
        "id": "demo-nvda",
        "title": "NVIDIA AI chips note",
        "text": "NVIDIA designs GPUs widely used for AI training and inference. The ecosystem includes hyperscalers and OEM partners.",
    },
    {
        "id": "demo-apple",
        "title": "Apple services and supply chain note",
        "text": "Apple's business includes devices and services; its hardware supply chain spans semiconductors, displays, and assembly partners.",
    },
]


def _client() -> QdrantClient:
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def _collection_mode_from_info(info: Any) -> str:
    """
    Returns one of:
    - "legacy": single unnamed dense vector
    - "named": named dense vectors (no sparse)
    - "hybrid": named dense vectors + sparse vectors (bm25)
    """
    params = getattr(getattr(info, "config", None), "params", None)
    vectors = getattr(params, "vectors", None)
    sparse_vectors = getattr(params, "sparse_vectors", None)

    named = isinstance(vectors, dict)
    has_sparse = isinstance(sparse_vectors, dict) and bool(sparse_vectors)

    if named and has_sparse:
        return "hybrid"
    if named:
        return "named"
    return "legacy"


def _dense_vector_size_from_info(info: Any) -> int | None:
    params = getattr(getattr(info, "config", None), "params", None)
    vectors = getattr(params, "vectors", None)

    if isinstance(vectors, dict):
        vp = vectors.get("dense") if vectors else None
        if vp is None and vectors:
            vp = next(iter(vectors.values()))
        size = getattr(vp, "size", None) if vp is not None else None
        return int(size) if size else None

    size = getattr(vectors, "size", None)
    return int(size) if size else None


def _ensure_collection(client: QdrantClient, collection: str, vector_size: int) -> str:
    """
    Ensures a collection exists and returns its vector mode.

    New collections are created as hybrid (dense + bm25 sparse) by default.
    """
    if client.collection_exists(collection):
        info = client.get_collection(collection_name=collection)
        existing_size = _dense_vector_size_from_info(info)
        if existing_size and int(existing_size) != int(vector_size):
            raise ValueError(
                f"Qdrant collection '{collection}' already exists with vector size {existing_size}, "
                f"but current embedding size is {vector_size}. "
                f"Use a new QDRANT_COLLECTION name or recreate the collection."
            )
        return _collection_mode_from_info(info)

    client.create_collection(
        collection_name=collection,
        vectors_config={"dense": VectorParams(size=vector_size, distance=Distance.COSINE)},
        sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
    )
    return "hybrid"


@lru_cache(maxsize=2)
def _default_company_registry() -> CompanyRegistry:
    """
    Best-effort registry for extracting A-share codes from user queries.

    This enables metadata-filtered retrieval (company_nodes) without requiring
    the Planner to always emit explicit tickers.
    """
    repo_root = Path(__file__).resolve().parents[3]
    merged: dict[str, str] = {}
    for fname in ("top50_tech_a_share.json", "top50_a_share.json"):
        p = repo_root / fname
        if not p.exists():
            continue
        try:
            reg = load_company_registry_from_json(p)
            merged.update(reg.code_to_name or {})
        except Exception:
            # Keep retrieval resilient even if the curated list is edited incorrectly.
            continue
    return CompanyRegistry(code_to_name=merged)


def _extract_query_company_codes(query: str) -> List[str]:
    try:
        ent = extract_entities(query or "", registry=_default_company_registry())
        return list(ent.get("company_codes") or [])
    except Exception:
        return []


def _build_query_filter(*, company_codes: List[str]) -> Filter | None:
    must_not: list[Any] = []
    if not settings.DEMO_SEED:
        must_not.append(FieldCondition(key="source", match=MatchValue(value="demo_seed")))

    should: list[Any] = []
    for code in company_codes or []:
        code = str(code or "").strip()
        if not code:
            continue
        should.append(FieldCondition(key="company_nodes", match=MatchValue(value=code)))

    if should or must_not:
        return Filter(should=should or None, must_not=must_not or None)
    return None


def _maybe_seed_demo(client: QdrantClient, collection: str, vector_size: int, *, mode: str) -> None:
    if not settings.DEMO_SEED:
        return

    try:
        count = client.count(collection_name=collection, exact=True).count
    except Exception:
        count = 0

    if count and count > 0:
        return

    dense_vecs = embed_texts([d["text"] for d in DEMO_DOCS])
    bm25_vecs = bm25_embed_texts([d["text"] for d in DEMO_DOCS]) if mode == "hybrid" else []
    points: list[PointStruct] = []
    for idx, doc in enumerate(DEMO_DOCS):
        dense = dense_vecs[idx]
        if len(dense) != vector_size:
            raise ValueError(
                f"Embedding dim mismatch while seeding Qdrant: expected {vector_size}, got {len(dense)}"
            )
        payload = {
            "title": doc["title"],
            "text": doc["text"],
            "source": "demo_seed",
            "doc_id": doc["id"],
        }
        if mode == "hybrid":
            vec: Any = {"dense": dense, "bm25": bm25_vecs[idx]}
        elif mode == "named":
            vec = {"dense": dense}
        else:
            vec = dense

        # Qdrant point IDs must be an unsigned integer or UUID (strings are not accepted).
        points.append(PointStruct(id=idx + 1, vector=vec, payload=payload))

    client.upsert(collection_name=collection, points=points)


def search_vector(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """
    Vector search against Qdrant. Returns a standard structure:
    [{content, source, score}, ...]
    """
    client = _client()
    collection = settings.QDRANT_COLLECTION

    query_vec = embed_query(query)
    vector_size = len(query_vec)

    mode = _ensure_collection(client, collection, vector_size)
    _maybe_seed_demo(client, collection, vector_size, mode=mode)

    company_codes = _extract_query_company_codes(query)
    q_filter = _build_query_filter(company_codes=company_codes)

    def _query_dense(f: Filter | None):
        resp = client.query_points(
            collection_name=collection,
            query=query_vec,
            using="dense" if mode in {"named", "hybrid"} else None,
            query_filter=f,
            limit=max_results,
            with_payload=True,
        )
        return resp.points or []

    def _query_bm25(f: Filter | None):
        if mode != "hybrid":
            return []
        bm25_query = bm25_embed_texts([query])[0]
        resp = client.query_points(
            collection_name=collection,
            query=bm25_query,
            using="bm25",
            query_filter=f,
            limit=max_results,
            with_payload=True,
        )
        return resp.points or []

    dense_hits = _query_dense(q_filter)
    bm25_hits = _query_bm25(q_filter)

    # If a strict company filter returns nothing, fall back to unfiltered search.
    if company_codes and (not dense_hits):
        dense_hits = _query_dense(_build_query_filter(company_codes=[]))
    if company_codes and (mode == "hybrid") and (not bm25_hits):
        bm25_hits = _query_bm25(_build_query_filter(company_codes=[]))

    results: List[Dict[str, Any]] = []
    for h in dense_hits:
        payload = h.payload or {}
        title = payload.get("title", "")
        text = payload.get("text", "")
        published_at = (
            str(payload.get("notice_date") or payload.get("published_at") or payload.get("publish_date") or "")
            .strip()
            or None
        )
        content = (title + "\n" if title else "") + text
        results.append(
            {
                "content": content.strip(),
                "source": f"qdrant:dense:{collection}:{h.id}",
                "score": float(h.score or 0.0),
                "published_at": published_at,
            }
        )

    for h in bm25_hits:
        payload = h.payload or {}
        title = payload.get("title", "")
        text = payload.get("text", "")
        published_at = (
            str(payload.get("notice_date") or payload.get("published_at") or payload.get("publish_date") or "")
            .strip()
            or None
        )
        content = (title + "\n" if title else "") + text
        results.append(
            {
                "content": content.strip(),
                "source": f"qdrant:bm25:{collection}:{h.id}",
                "score": float(h.score or 0.0),
                "published_at": published_at,
            }
        )

    return results
