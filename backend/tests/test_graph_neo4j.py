import os
import importlib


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
