from __future__ import annotations

from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import settings
from app.tools.embeddings import embed_query, embed_texts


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


def _ensure_collection(client: QdrantClient, collection: str, vector_size: int) -> None:
    if client.collection_exists(collection):
        return
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def _maybe_seed_demo(client: QdrantClient, collection: str, vector_size: int) -> None:
    if not settings.DEMO_SEED:
        return

    try:
        count = client.count(collection_name=collection, exact=True).count
    except Exception:
        count = 0

    if count and count > 0:
        return

    vectors = embed_texts([d["text"] for d in DEMO_DOCS])
    points: list[PointStruct] = []
    for idx, doc in enumerate(DEMO_DOCS):
        vec = vectors[idx]
        if len(vec) != vector_size:
            raise ValueError(
                f"Embedding dim mismatch while seeding Qdrant: expected {vector_size}, got {len(vec)}"
            )
        payload = {
            "title": doc["title"],
            "text": doc["text"],
            "source": "demo_seed",
            "doc_id": doc["id"],
        }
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

    _ensure_collection(client, collection, vector_size)
    _maybe_seed_demo(client, collection, vector_size)

    resp = client.query_points(
        collection_name=collection,
        query=query_vec,
        limit=max_results,
        with_payload=True,
    )
    hits = resp.points or []

    results: List[Dict[str, Any]] = []
    for h in hits:
        payload = h.payload or {}
        title = payload.get("title", "")
        text = payload.get("text", "")
        content = (title + "\n" if title else "") + text
        source_url = payload.get("source_url")
        results.append(
            {
                "content": content.strip(),
                "source": str(source_url) if source_url else f"qdrant:{collection}:{h.id}",
                "score": float(h.score or 0.0),
            }
        )
    return results
