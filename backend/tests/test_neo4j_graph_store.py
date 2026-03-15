import uuid


def test_neo4j_store_can_upsert_company_event_and_relation():
    """
    Basic smoke test for Neo4j graph store:
    - upsert Company + Event nodes
    - create INVOLVED_IN relationship
    """
    from neo4j import GraphDatabase

    from app.core.config import settings

    # Module under test (not yet implemented in this RED stage).
    import app.ingest.stores.neo4j_store as store  # noqa: F401

    test_code = f"TEST{uuid.uuid4().hex[:6]}"
    test_company_key = f"code:{test_code}"
    test_event_key = f"doc:test:{uuid.uuid4().hex}"

    store.ensure_schema()
    store.upsert_company(name="TestCo", code=test_code, tags=["test"])
    store.upsert_event(
        key=test_event_key,
        title="Test Event",
        notice_date="2026-03-15",
        source="test",
        source_url="https://example.com",
    )
    store.merge_relation(
        from_key=test_company_key,
        rel_type="INVOLVED_IN",
        to_key=test_event_key,
        props={"source": "test"},
    )

    driver = GraphDatabase.driver(settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD))
    try:
        with driver.session() as session:
            rec = session.run(
                """
                MATCH (c:Company {key:$ck})-[r:INVOLVED_IN]->(e:Event {key:$ek})
                RETURN count(r) AS c
                """,
                ck=test_company_key,
                ek=test_event_key,
            ).single()
            assert rec and int(rec.get("c") or 0) == 1
    finally:
        try:
            with driver.session() as session:
                session.run(
                    """
                    MATCH (c:Company {key:$ck}) DETACH DELETE c
                    """,
                    ck=test_company_key,
                )
                session.run(
                    """
                    MATCH (e:Event {key:$ek}) DETACH DELETE e
                    """,
                    ek=test_event_key,
                )
        finally:
            driver.close()

