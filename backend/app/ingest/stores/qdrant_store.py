from __future__ import annotations

import uuid
from typing import Any, Dict, Iterable, List

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import settings
from app.tools.embeddings import embed_texts


_UUID_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-000000000001")


def _client() -> QdrantClient:
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def _ensure_collection(client: QdrantClient, collection: str, vector_size: int) -> None:
    if client.collection_exists(collection):
        # Guardrail: fail loudly if vector size mismatches to avoid silent corruption.
        info = client.get_collection(collection_name=collection)
        existing_size = getattr(getattr(info, "config", None), "params", None)
        existing_size = getattr(getattr(existing_size, "vectors", None), "size", None)
        if existing_size and int(existing_size) != int(vector_size):
            raise ValueError(
                f"Qdrant collection '{collection}' already exists with vector size {existing_size}, "
                f"but current embedding size is {vector_size}. "
                f"Use a new QDRANT_COLLECTION name or recreate the collection."
            )
        return

    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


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
    collection = settings.QDRANT_COLLECTION
    _ensure_collection(client, collection, vector_size)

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

        points.append(
            PointStruct(
                id=point_id,
                vector=vectors[idx],
                payload=payload,
            )
        )

    client.upsert(collection_name=collection, points=points)
    return ids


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

