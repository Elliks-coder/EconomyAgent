from __future__ import annotations

from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from app.core.config import settings
from app.tools.bm25_sparse import bm25_embed_texts


def _client() -> QdrantClient:
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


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


def _ensure_hybrid_collection(client: QdrantClient, *, collection: str, dense_size: int) -> None:
    if client.collection_exists(collection):
        info = client.get_collection(collection_name=collection)
        existing_size = _dense_vector_size_from_info(info)
        if existing_size and int(existing_size) != int(dense_size):
            raise ValueError(
                f"Qdrant collection '{collection}' already exists with vector size {existing_size}, "
                f"but expected {dense_size}. Use a new destination collection name."
            )
        return

    client.create_collection(
        collection_name=collection,
        vectors_config={"dense": VectorParams(size=int(dense_size), distance=Distance.COSINE)},
        sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
    )


def backfill_qdrant_bm25(
    *,
    src_collection: str,
    dst_collection: str,
    batch_size: int = 128,
    limit: int = 0,
) -> Dict[str, Any]:
    """
    Backfill BM25 sparse vectors for an existing dense-only collection into a new hybrid collection.

    This avoids re-embedding dense vectors (cost-saving) by copying existing dense vectors and payload
    while computing bm25 sparse vectors from payload["text"].
    """
    src_collection = str(src_collection or "").strip()
    dst_collection = str(dst_collection or "").strip()
    if not src_collection or not dst_collection:
        raise ValueError("src_collection and dst_collection are required")

    batch_size = int(batch_size) if int(batch_size) > 0 else 128
    limit = int(limit) if int(limit or 0) > 0 else 0

    client = _client()
    if not client.collection_exists(src_collection):
        raise ValueError(f"Source collection does not exist: {src_collection}")

    src_info = client.get_collection(collection_name=src_collection)
    dense_size = _dense_vector_size_from_info(src_info)
    if not dense_size:
        raise ValueError(f"Could not determine dense vector size for source collection: {src_collection}")

    _ensure_hybrid_collection(client, collection=dst_collection, dense_size=int(dense_size))

    scanned = 0
    upserted = 0
    skipped_no_dense = 0

    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=src_collection,
            with_vectors=True,
            with_payload=True,
            limit=batch_size,
            offset=offset,
        )
        if not records:
            break

        # Apply global limit by trimming the last batch.
        if limit and (scanned + len(records) > limit):
            records = records[: max(0, limit - scanned)]

        texts = [str((r.payload or {}).get("text") or "") for r in records]
        bm25_vecs = bm25_embed_texts(texts) if records else []

        points: List[PointStruct] = []
        for i, r in enumerate(records):
            payload = r.payload or {}

            vec = r.vector
            dense_vec = None
            if isinstance(vec, dict):
                dense_vec = vec.get("dense")
                if dense_vec is None and vec:
                    dense_vec = next(iter(vec.values()))
            else:
                dense_vec = vec

            if dense_vec is None:
                skipped_no_dense += 1
                continue

            points.append(
                PointStruct(
                    id=r.id,
                    vector={"dense": dense_vec, "bm25": bm25_vecs[i]},
                    payload=payload,
                )
            )

        if points:
            client.upsert(collection_name=dst_collection, points=points)
            upserted += len(points)

        scanned += len(records)

        if limit and scanned >= limit:
            break
        if offset is None:
            break

    return {
        "src_collection": src_collection,
        "dst_collection": dst_collection,
        "scanned": int(scanned),
        "upserted": int(upserted),
        "skipped_no_dense": int(skipped_no_dense),
    }

