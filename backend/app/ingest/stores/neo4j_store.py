from __future__ import annotations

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
