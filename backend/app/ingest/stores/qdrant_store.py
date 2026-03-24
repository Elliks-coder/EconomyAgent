from __future__ import annotations

import uuid
from typing import Any, Dict, Iterable, List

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
from app.tools.embeddings import embed_texts


_UUID_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-000000000001")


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
    Existing collections are kept as-is to avoid breaking already-ingested data.
    """
    if client.collection_exists(collection):
        info = client.get_collection(collection_name=collection)

        # Guardrail: fail loudly if vector size mismatches to avoid silent corruption.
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


def _make_point_id(*, doc_id: str, chunk_kind: str, chunk_index: int) -> str:
    raw = f"{doc_id}:{chunk_kind}:{chunk_index}"
    return str(uuid.uuid5(_UUID_NAMESPACE, raw))


def upsert_text_chunks(
    *,
    doc_id: str,
    title: str,
    chunks: List[str],
    chunk_metadatas: List[Dict[str, Any]],
    payload_common: Dict[str, Any],
    collection_name: str | None = None,
) -> List[str]:
    """
    Upsert a list of text chunks into Qdrant using deterministic point IDs.

    `chunk_metadatas` must be same length as `chunks` and include at least:
    - chunk_kind: str
    - chunk_index: int
    """
    if len(chunks) != len(chunk_metadatas):
        raise ValueError("chunks and chunk_metadatas length mismatch")

    if not chunks:
        return []

    vectors = embed_texts(chunks)
    vector_size = len(vectors[0]) if vectors else 0

    client = _client()
    collection = collection_name or settings.QDRANT_COLLECTION
    mode = _ensure_collection(client, collection, vector_size)

    bm25_vectors = bm25_embed_texts(chunks) if mode == "hybrid" else []
    if bm25_vectors and len(bm25_vectors) != len(chunks):
        raise ValueError("BM25 sparse vectors length mismatch")

    points: list[PointStruct] = []
    ids: list[str] = []

    for idx, text in enumerate(chunks):
        meta = chunk_metadatas[idx] or {}
        chunk_kind = str(meta.get("chunk_kind") or "text")
        chunk_index = int(meta.get("chunk_index") if meta.get("chunk_index") is not None else idx)

        point_id = _make_point_id(doc_id=doc_id, chunk_kind=chunk_kind, chunk_index=chunk_index)
        ids.append(point_id)

        payload = dict(payload_common or {})
        payload.update(
            {
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "chunk_kind": chunk_kind,
                "chunk_index": chunk_index,
            }
        )
        # Include any other per-chunk metadata keys (excluding reserved duplicates).
        for k, v in meta.items():
            if k in {"chunk_kind", "chunk_index"}:
                continue
            payload[k] = v

        if mode == "hybrid":
            vec: Any = {"dense": vectors[idx], "bm25": bm25_vectors[idx]}
        elif mode == "named":
            vec = {"dense": vectors[idx]}
        else:
            vec = vectors[idx]

        points.append(
            PointStruct(
                id=point_id,
                vector=vec,
                payload=payload,
            )
        )

    client.upsert(collection_name=collection, points=points)
    return ids


def _format_point_results(points: list[Any], *, collection: str, route: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for hit in points:
        payload = hit.payload or {}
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
                "source": f"qdrant:{route}:{collection}:{hit.id}",
                "score": float(hit.score or 0.0),
                "published_at": published_at,
            }
        )
    return results


def search_text_chunks(
    query: str,
    max_results: int = 3,
    *,
    collection_name: str | None = None,
    query_filter: Filter | None = None,
    seed_demo: bool = False,
) -> List[Dict[str, Any]]:
    """
    Generic Qdrant text search helper that can target an arbitrary collection.

    Used by episodic memory so it can live in a dedicated Qdrant collection
    without reusing the main announcement/news collection.
    """
    client = _client()
    collection = collection_name or settings.QDRANT_COLLECTION

    query_vec = embed_query(query)
    vector_size = len(query_vec)

    mode = _ensure_collection(client, collection, vector_size)
    if seed_demo and collection == settings.QDRANT_COLLECTION:
        _maybe_seed_demo(client, collection, vector_size, mode=mode)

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

    dense_hits = _query_dense(query_filter)
    bm25_hits = _query_bm25(query_filter)

    results: List[Dict[str, Any]] = []
    results.extend(_format_point_results(dense_hits, collection=collection, route="dense"))
    results.extend(_format_point_results(bm25_hits, collection=collection, route="bm25"))
    return results


def count_doc_points(doc_id: str) -> int:
    client = _client()
    collection = settings.QDRANT_COLLECTION
    if not client.collection_exists(collection):
        return 0

    resp = client.count(
        collection_name=collection,
        count_filter=Filter(
            must=[
                FieldCondition(
                    key="doc_id",
                    match=MatchValue(value=str(doc_id)),
                )
            ]
        ),
        exact=True,
    )
    return int(resp.count or 0)


def doc_has_points(doc_id: str) -> bool:
    return count_doc_points(doc_id) > 0


def count_doc_points_by_kind(doc_id: str, chunk_kind: str) -> int:
    """
    Count points for a given doc_id and a specific chunk_kind.

    This enables "upgrade" ingestion flows (e.g. title-only -> PDF markdown)
    without re-embedding existing chunks unnecessarily.
    """
    client = _client()
    collection = settings.QDRANT_COLLECTION
    if not client.collection_exists(collection):
        return 0

    resp = client.count(
        collection_name=collection,
        count_filter=Filter(
            must=[
                FieldCondition(
                    key="doc_id",
                    match=MatchValue(value=str(doc_id)),
                ),
                FieldCondition(
                    key="chunk_kind",
                    match=MatchValue(value=str(chunk_kind)),
                ),
            ]
        ),
        exact=True,
    )
    return int(resp.count or 0)


def doc_has_chunk_kind(doc_id: str, chunk_kind: str) -> bool:
    return count_doc_points_by_kind(doc_id, chunk_kind) > 0

