import os
import importlib
import uuid


def test_neo4j_graph_search_returns_demo_results():
    os.environ["DEMO_SEED"] = "true"
    os.environ["NEO4J_URI"] = os.environ.get("NEO4J_URI", "bolt://localhost:7689")
    os.environ["NEO4J_USER"] = os.environ.get("NEO4J_USER", "neo4j")
    os.environ["NEO4J_PASSWORD"] = os.environ.get("NEO4J_PASSWORD", "economyagent")

    import app.core.config as config
    import app.tools.graph_neo4j as graph_neo4j

    importlib.reload(config)
    importlib.reload(graph_neo4j)

    results = graph_neo4j.search_graph("宁德时代", max_results=5)
    assert isinstance(results, list)
    assert len(results) > 0
    assert all(isinstance(r.get("content"), str) and r.get("content") for r in results)
    assert all(isinstance(r.get("source"), str) and r.get("source") for r in results)
    assert all(isinstance(r.get("score"), float) for r in results)


def test_neo4j_graph_search_returns_real_results_when_seeded():
    os.environ["DEMO_SEED"] = "false"
    os.environ["NEO4J_URI"] = os.environ.get("NEO4J_URI", "bolt://localhost:7689")
    os.environ["NEO4J_USER"] = os.environ.get("NEO4J_USER", "neo4j")
    os.environ["NEO4J_PASSWORD"] = os.environ.get("NEO4J_PASSWORD", "economyagent")

    import app.core.config as config
    import app.tools.graph_neo4j as graph_neo4j
    import app.ingest.stores.neo4j_store as store

    importlib.reload(config)
    importlib.reload(graph_neo4j)

    test_code = f"TEST{uuid.uuid4().hex[:6]}"
    event_key = f"doc:test:{uuid.uuid4().hex}"

    store.ensure_schema()
    company_key = store.upsert_company(name="TestCo", code=test_code, tags=["test"])
    store.upsert_event(
        key=event_key,
        title="Test Event",
        notice_date="2026-03-15",
        source="test",
        source_url="https://example.com",
    )
    store.merge_relation(
        from_key=company_key,
        rel_type="INVOLVED_IN",
        to_key=event_key,
        props={"role": "issuer", "source": "test"},
    )

    try:
        results = graph_neo4j.search_graph(test_code, max_results=5)
        assert isinstance(results, list)
        assert len(results) > 0
    finally:
        # Cleanup the test nodes.
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(
            config.settings.NEO4J_URI,
            auth=(config.settings.NEO4J_USER, config.settings.NEO4J_PASSWORD),
        )
        try:
            with driver.session() as session:
                session.run("MATCH (e:Event {key:$k}) DETACH DELETE e", k=event_key)
                session.run("MATCH (c:Company {key:$k}) DETACH DELETE c", k=company_key)
        finally:
            driver.close()
