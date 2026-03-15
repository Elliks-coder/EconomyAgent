from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from app.core.config import settings
from app.ingest.entities.company_registry import CompanyRegistry
from app.ingest.stores import neo4j_store


def _qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def _iter_unique_docs_from_qdrant(
    *,
    client: QdrantClient,
    collection: str,
    max_docs: int,
    sources: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Best-effort doc-level aggregation from Qdrant payloads.

    We store multiple points per doc (chunks), but Neo4j wants doc-level Event nodes.
    This function scrolls Qdrant and returns a map: doc_id -> representative payload.
    """
    flt_must: list[Any] = []
    flt_must_not: list[Any] = [
        FieldCondition(key="source", match=MatchValue(value="demo_seed")),
    ]

    if sources:
        flt_must.append(FieldCondition(key="source", match=MatchAny(any=sources)))

    scroll_filter = Filter(must=flt_must or None, must_not=flt_must_not or None)

    docs: dict[str, dict[str, Any]] = {}
    offset = None
    batch_size = 256

    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=scroll_filter,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points or []:
            payload = dict(p.payload or {})
            doc_id = str(payload.get("doc_id") or "").strip()
            if not doc_id:
                continue
            if doc_id in docs:
                # Merge some doc-level fields if present on later chunks.
                cur = docs[doc_id]
                for k in ("title", "notice_date", "source", "source_url", "stock_code", "stock_name"):
                    if not cur.get(k) and payload.get(k):
                        cur[k] = payload.get(k)
                # Union company_nodes when present.
                if payload.get("company_nodes"):
                    cur_nodes = set(cur.get("company_nodes") or [])
                    for v in payload.get("company_nodes") or []:
                        if v:
                            cur_nodes.add(str(v))
                    cur["company_nodes"] = sorted(cur_nodes)
                continue

            docs[doc_id] = payload
            if max_docs and max_docs > 0 and len(docs) >= int(max_docs):
                return docs

        if offset is None:
            break

    return docs


def backfill_neo4j_from_qdrant(
    *,
    max_docs: int = 5_000,
    sources: Optional[List[str]] = None,
    registry: Optional[CompanyRegistry] = None,
) -> Dict[str, Any]:
    """
    Build/refresh Neo4j Event timeline from already-ingested Qdrant documents.

    This avoids re-embedding PDFs and is suitable for "cold start" graph building
    after vector ingestion has been completed.
    """
    stats: Dict[str, Any] = {
        "scanned_docs": 0,
        "backfilled_docs": 0,
        "skipped_missing": 0,
        "errors": 0,
        "error_samples": [],
    }

    def record_error(stage: str, exc: Exception, *, doc_id: str | None = None) -> None:
        stats["errors"] += 1
        samples: list[str] = stats.get("error_samples") or []
        if len(samples) >= 10:
            stats["error_samples"] = samples
            return
        parts: list[str] = [f"stage={stage}"]
        if doc_id:
            parts.append(f"doc_id={doc_id}")
        parts.append(f"error={type(exc).__name__}: {exc}")
        samples.append(" ".join(parts))
        stats["error_samples"] = samples

    registry = registry or CompanyRegistry()

    client = _qdrant_client()
    collection = settings.QDRANT_COLLECTION
    if not client.collection_exists(collection):
        return stats

    docs = _iter_unique_docs_from_qdrant(
        client=client, collection=collection, max_docs=int(max_docs), sources=sources
    )
    stats["scanned_docs"] = len(docs)

    try:
        neo4j_store.ensure_schema()
    except Exception as e:
        record_error("ensure_schema", e)
        return stats

    for doc_id, payload in docs.items():
        try:
            title = str(payload.get("title") or "").strip()
            notice_date = str(payload.get("notice_date") or "").strip() or None
            source = str(payload.get("source") or "").strip() or "qdrant"
            source_url = str(payload.get("source_url") or "").strip() or ""
            stock_code = str(payload.get("stock_code") or "").strip() or None
            stock_name = str(payload.get("stock_name") or "").strip() or None

            if not title or not source_url or not stock_code:
                stats["skipped_missing"] += 1
                continue

            company_key = neo4j_store.upsert_company(
                name=stock_name or stock_code,
                code=stock_code,
                tags=["a_share"] if stock_code and stock_code.isdigit() else [],
            )
            neo4j_store.upsert_event(
                key=str(doc_id),
                title=title,
                notice_date=notice_date,
                source=source,
                source_url=source_url,
                props={"stock_code": stock_code, "stock_name": stock_name or ""},
            )
            neo4j_store.merge_relation(
                from_key=company_key,
                rel_type="INVOLVED_IN",
                to_key=str(doc_id),
                props={"role": "issuer", "source": "qdrant_backfill"},
            )

            # Mention edges (best-effort).
            nodes = payload.get("company_nodes") or []
            for c in nodes:
                c = str(c or "").strip()
                if not c or c == stock_code:
                    continue
                name = registry.lookup_name(c) or c
                ck = neo4j_store.upsert_company(name=name, code=c, tags=["mentioned"])
                neo4j_store.merge_relation(
                    from_key=ck,
                    rel_type="INVOLVED_IN",
                    to_key=str(doc_id),
                    props={"role": "mentioned", "source": "qdrant_backfill"},
                )

            stats["backfilled_docs"] += 1
        except Exception as e:
            record_error("backfill_doc", e, doc_id=doc_id)

    try:
        neo4j_store.close_driver()
    except Exception:
        pass

    return stats

