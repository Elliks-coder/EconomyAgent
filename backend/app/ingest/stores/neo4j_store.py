from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Iterable, List, Optional

from neo4j import GraphDatabase

from app.core.config import settings


_ALLOWED_REL_TYPES = {
    "COMPETES_WITH",
    "SUPPLIES_TO",
    "INVESTS_IN",
    "SUBSIDIARY_OF",
    "COOPERATES_WITH",
    "LEADS",
    "DEVELOPS",
    "BELONGS_TO",
    "INVOLVED_IN",
}
_SEMANTIC_MEMORY_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-000000000002")

_DRIVER = None


def _get_driver():
    global _DRIVER
    if _DRIVER is None:
        _DRIVER = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
    return _DRIVER


def close_driver() -> None:
    global _DRIVER
    if _DRIVER is not None:
        try:
            _DRIVER.close()
        finally:
            _DRIVER = None


def ensure_schema() -> None:
    """
    Create minimal constraints/indexes for the knowledge graph (idempotent).
    """
    driver = _get_driver()
    stmts = [
        "CREATE CONSTRAINT company_key IF NOT EXISTS FOR (c:Company) REQUIRE c.key IS UNIQUE",
        "CREATE CONSTRAINT event_key IF NOT EXISTS FOR (e:Event) REQUIRE e.key IS UNIQUE",
        "CREATE CONSTRAINT person_key IF NOT EXISTS FOR (p:Person) REQUIRE p.key IS UNIQUE",
        "CREATE CONSTRAINT product_key IF NOT EXISTS FOR (p:Product) REQUIRE p.key IS UNIQUE",
        "CREATE CONSTRAINT industry_key IF NOT EXISTS FOR (i:Industry) REQUIRE i.key IS UNIQUE",
        "CREATE INDEX company_name IF NOT EXISTS FOR (c:Company) ON (c.name)",
        "CREATE INDEX company_code IF NOT EXISTS FOR (c:Company) ON (c.code)",
        "CREATE INDEX event_title IF NOT EXISTS FOR (e:Event) ON (e.title)",
        "CREATE INDEX person_name IF NOT EXISTS FOR (p:Person) ON (p.name)",
        "CREATE INDEX product_name IF NOT EXISTS FOR (p:Product) ON (p.name)",
        "CREATE INDEX industry_name IF NOT EXISTS FOR (i:Industry) ON (i.name)",
        "CREATE CONSTRAINT semantic_memory_key IF NOT EXISTS FOR (m:SemanticMemory) REQUIRE m.key IS UNIQUE",
        "CREATE INDEX semantic_memory_content IF NOT EXISTS FOR (m:SemanticMemory) ON (m.content)",
        "CREATE INDEX semantic_memory_subject IF NOT EXISTS FOR (m:SemanticMemory) ON (m.subject)",
        "CREATE INDEX semantic_memory_object IF NOT EXISTS FOR (m:SemanticMemory) ON (m.object)",
    ]
    with driver.session() as session:
        for s in stmts:
            session.run(s)


def company_key(*, name: str, code: str | None = None) -> str:
    """
    Stable Company node key.
    - if code is present: "code:<code>"
    - else: "name:<name>"
    """
    code = (code or "").strip()
    name = (name or "").strip()
    if code:
        return f"code:{code}"
    if not name:
        raise ValueError("company name is required when code is empty")
    return f"name:{name}"


def upsert_company(
    *,
    name: str,
    code: str | None = None,
    tags: Optional[Iterable[str]] = None,
    props: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Upsert a Company node and return its key.
    """
    name = (name or "").strip()
    code = (code or "").strip() or None
    key = company_key(name=name, code=code)

    tags_list: List[str] = []
    for t in (tags or []):
        t = (t or "").strip()
        if t and t not in tags_list:
            tags_list.append(t)

    p = dict(props or {})
    p.update({"key": key, "name": name, "code": code, "tags": tags_list})

    driver = _get_driver()
    with driver.session() as session:
        session.run(
            """
            MERGE (c:Company {key:$key})
            ON CREATE SET c.created_at = datetime()
            SET c.name = $name,
                c.code = $code,
                c.tags = $tags,
                c.updated_at = datetime()
            WITH c
            SET c += $extra
            """,
            key=key,
            name=name,
            code=code,
            tags=tags_list,
            extra=dict(props or {}),
        )
    return key


def person_key(*, name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise ValueError("person name is required")
    return f"person:{name}"


def upsert_person(*, name: str, props: Optional[Dict[str, Any]] = None) -> str:
    name = (name or "").strip()
    key = person_key(name=name)
    driver = _get_driver()
    with driver.session() as session:
        session.run(
            """
            MERGE (p:Person {key:$key})
            ON CREATE SET p.created_at = datetime()
            SET p.name = $name,
                p.updated_at = datetime()
            WITH p
            SET p += $extra
            """,
            key=key,
            name=name,
            extra=dict(props or {}),
        )
    return key


def product_key(*, name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise ValueError("product name is required")
    return f"product:{name}"


def upsert_product(*, name: str, props: Optional[Dict[str, Any]] = None) -> str:
    name = (name or "").strip()
    key = product_key(name=name)
    driver = _get_driver()
    with driver.session() as session:
        session.run(
            """
            MERGE (p:Product {key:$key})
            ON CREATE SET p.created_at = datetime()
            SET p.name = $name,
                p.updated_at = datetime()
            WITH p
            SET p += $extra
            """,
            key=key,
            name=name,
            extra=dict(props or {}),
        )
    return key


def industry_key(*, name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise ValueError("industry name is required")
    return f"industry:{name}"


def upsert_industry(*, name: str, props: Optional[Dict[str, Any]] = None) -> str:
    name = (name or "").strip()
    key = industry_key(name=name)
    driver = _get_driver()
    with driver.session() as session:
        session.run(
            """
            MERGE (i:Industry {key:$key})
            ON CREATE SET i.created_at = datetime()
            SET i.name = $name,
                i.updated_at = datetime()
            WITH i
            SET i += $extra
            """,
            key=key,
            name=name,
            extra=dict(props or {}),
        )
    return key


def upsert_event(
    *,
    key: str,
    title: str,
    notice_date: str | None,
    source: str,
    source_url: str,
    props: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Upsert an Event node (disclosure/announcement/news) and return its key.
    """
    key = (key or "").strip()
    if not key:
        raise ValueError("event key is required")

    driver = _get_driver()
    with driver.session() as session:
        session.run(
            """
            MERGE (e:Event {key:$key})
            ON CREATE SET e.created_at = datetime()
            SET e.title = $title,
                e.notice_date = $notice_date,
                e.source = $source,
                e.source_url = $source_url,
                e.updated_at = datetime()
            WITH e
            SET e += $extra
            """,
            key=key,
            title=str(title or ""),
            notice_date=str(notice_date or ""),
            source=str(source or ""),
            source_url=str(source_url or ""),
            extra=dict(props or {}),
        )
    return key


def merge_relation(
    *,
    from_key: str,
    rel_type: str,
    to_key: str,
    props: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Create/merge a relationship between two nodes with `key` properties.
    """
    from_key = (from_key or "").strip()
    to_key = (to_key or "").strip()
    if not from_key or not to_key:
        raise ValueError("from_key and to_key are required")

    rel_type = (rel_type or "").strip().upper()
    if rel_type not in _ALLOWED_REL_TYPES:
        raise ValueError(f"Unsupported relationship type: {rel_type}")

    driver = _get_driver()
    cypher = f"""
    MATCH (a {{key:$from_key}}), (b {{key:$to_key}})
    MERGE (a)-[r:{rel_type}]->(b)
    ON CREATE SET r.created_at = datetime()
    SET r.updated_at = datetime()
    SET r += $props
    """
    with driver.session() as session:
        session.run(cypher, from_key=from_key, to_key=to_key, props=dict(props or {}))


def merge_relation_with_key(
    *,
    from_key: str,
    rel_type: str,
    to_key: str,
    rel_key: str,
    props: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Evidence-level relationship upsert.

    Unlike `merge_relation`, this function keeps multiple relationships of the same
    type between the same nodes by using a deterministic `rel_key`.
    """
    from_key = (from_key or "").strip()
    to_key = (to_key or "").strip()
    rel_key = (rel_key or "").strip()
    if not from_key or not to_key or not rel_key:
        raise ValueError("from_key, to_key and rel_key are required")

    rel_type = (rel_type or "").strip().upper()
    if rel_type not in _ALLOWED_REL_TYPES:
        raise ValueError(f"Unsupported relationship type: {rel_type}")

    driver = _get_driver()
    cypher = f"""
    MATCH (a {{key:$from_key}}), (b {{key:$to_key}})
    MERGE (a)-[r:{rel_type} {{key:$rel_key}}]->(b)
    ON CREATE SET r.created_at = datetime()
    SET r.updated_at = datetime()
    SET r += $props
    """
    with driver.session() as session:
        session.run(
            cypher,
            from_key=from_key,
            to_key=to_key,
            rel_key=rel_key,
            props=dict(props or {}),
        )


def _safe_neo4j_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_safe_neo4j_value(item) for item in value]
    if isinstance(value, tuple):
        return [_safe_neo4j_value(item) for item in value]
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _safe_neo4j_props(props: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    safe: Dict[str, Any] = {}
    for key, value in dict(props or {}).items():
        safe[key] = _safe_neo4j_value(value)
    return safe


def _derive_semantic_memory_key(
    *,
    content: str,
    subject: str | None = None,
    relation: str | None = None,
    object: str | None = None,
    source_task_id: str | None = None,
    key: str | None = None,
) -> str:
    key = (key or "").strip()
    if key:
        return key

    seed = "||".join(
        [
            str(content or "").strip(),
            str(subject or "").strip(),
            str(relation or "").strip(),
            str(object or "").strip(),
            str(source_task_id or "").strip(),
        ]
    )
    return f"semantic:{uuid.uuid5(_SEMANTIC_MEMORY_NAMESPACE, seed)}"


def upsert_semantic_memory(
    *,
    content: str,
    subject: str | None = None,
    relation: str | None = None,
    object: str | None = None,
    key: str | None = None,
    kind: str = "fact",
    source_task_id: str | None = None,
    confidence: float | None = None,
    evidence_refs: Optional[Iterable[str]] = None,
    props: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Upsert a project-global semantic memory fact into Neo4j.
    """
    content = (content or "").strip()
    if not content:
        raise ValueError("content is required")

    semantic_key = _derive_semantic_memory_key(
        content=content,
        subject=subject,
        relation=relation,
        object=object,
        source_task_id=source_task_id,
        key=key,
    )

    driver = _get_driver()
    cypher = """
    MERGE (m:SemanticMemory {key:$key})
    ON CREATE SET m.created_at = datetime()
    SET m.kind = $kind,
        m.content = $content,
        m.subject = $subject,
        m.relation = $relation,
        m.object = $object,
        m.source_task_id = $source_task_id,
        m.confidence = $confidence,
        m.evidence_refs = $evidence_refs,
        m.updated_at = datetime()
    WITH m
    SET m += $extra
    RETURN m.key AS key
    """
    with driver.session() as session:
        rec = session.run(
            cypher,
            key=semantic_key,
            kind=str(kind or "fact"),
            content=content,
            subject=(subject or "").strip() or None,
            relation=(relation or "").strip() or None,
            object=(object or "").strip() or None,
            source_task_id=(source_task_id or "").strip() or None,
            confidence=confidence,
            evidence_refs=list(evidence_refs or []),
            extra=_safe_neo4j_props(props),
        ).single()
    return str(rec.get("key")) if rec and rec.get("key") else semantic_key


def search_semantic_memory(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search the project-global semantic memory layer.
    """
    q = (query or "").strip()
    if not q:
        return []

    driver = _get_driver()
    with driver.session() as session:
        records = session.run(
            """
            MATCH (m:SemanticMemory)
            WHERE toLower(coalesce(m.content, '')) CONTAINS toLower($q)
               OR toLower(coalesce(m.subject, '')) CONTAINS toLower($q)
               OR toLower(coalesce(m.object, '')) CONTAINS toLower($q)
               OR toLower(coalesce(m.relation, '')) CONTAINS toLower($q)
            RETURN
              m.key AS key,
              m.content AS content,
              m.kind AS kind,
              m.subject AS subject,
              m.relation AS relation,
              m.object AS object,
              m.source_task_id AS source_task_id,
              m.confidence AS confidence,
              m.evidence_refs AS evidence_refs,
              coalesce(toString(m.updated_at), toString(m.created_at)) AS published_at
            ORDER BY coalesce(m.confidence, 0) DESC, coalesce(m.updated_at, m.created_at) DESC
            LIMIT $limit
            """,
            q=q,
            limit=max_results,
        )

        results: List[Dict[str, Any]] = []
        for rec in records:
            key = rec.get("key") or ""
            confidence = rec.get("confidence")
            content = str(rec.get("content") or "").strip()
            subject = str(rec.get("subject") or "").strip()
            relation = str(rec.get("relation") or "").strip()
            object_ = str(rec.get("object") or "").strip()

            summary = content
            if subject or relation or object_:
                triple = " - ".join([part for part in [subject, relation, object_] if part])
                summary = f"{triple}: {content}" if content else triple

            results.append(
                {
                    "content": summary.strip(),
                    "source": f"neo4j:semantic:{key}" if key else "neo4j:semantic",
                    "score": float(confidence or 0.75),
                    "published_at": str(rec.get("published_at") or "").strip() or None,
                }
            )

        return results
