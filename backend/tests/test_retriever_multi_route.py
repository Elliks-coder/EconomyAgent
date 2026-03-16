import os
import importlib

import pytest


@pytest.mark.asyncio
async def test_retriever_supports_vector_and_graph_routes():
    # Force local embeddings so vector route doesn't require external API.
    os.environ["EMBEDDINGS_MODE"] = "local"
    os.environ["LOCAL_EMBEDDINGS_DIM"] = "64"
    os.environ["DEMO_SEED"] = "true"

    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = "fin_deep_research_test_retriever"

    os.environ["NEO4J_URI"] = os.environ.get("NEO4J_URI", "bolt://localhost:7689")
    os.environ["NEO4J_USER"] = os.environ.get("NEO4J_USER", "neo4j")
    os.environ["NEO4J_PASSWORD"] = os.environ.get("NEO4J_PASSWORD", "economyagent")

    import app.core.config as config
    import app.tools.embeddings as embeddings
    import app.tools.vector_qdrant as vector_qdrant
    import app.tools.graph_neo4j as graph_neo4j
    import app.graph.nodes.retriever as retriever
    from app.graph.state import SubQuery

    # Reload to pick up env vars for this test.
    importlib.reload(config)
    importlib.reload(embeddings)
    importlib.reload(vector_qdrant)
    importlib.reload(graph_neo4j)
    importlib.reload(retriever)

    state = {
        "original_query": "demo",
        "sub_queries": [
            SubQuery(query="CATL battery supplier", tool_name="vector"),
            SubQuery(query="宁德时代", tool_name="graph"),
        ],
        "gathered_contexts": [],
        "report_draft": None,
        "current_iteration": 0,
        "messages": [],
    }

    out = await retriever.retriever_node(state)
    contexts = out.get("gathered_contexts") or []
    assert len(contexts) > 0

    sources = [c.source for c in contexts]
    assert any(str(s).startswith("qdrant:") for s in sources)
    assert any(str(s).startswith("graph:") for s in sources)


@pytest.mark.asyncio
async def test_retriever_auto_falls_back_to_vector_when_plan_has_no_vector():
    # When the planner doesn't explicitly ask for `vector`, we still want a
    # baseline internal-knowledge lookup to avoid returning only web/mock info.
    os.environ["EMBEDDINGS_MODE"] = "local"
    os.environ["LOCAL_EMBEDDINGS_DIM"] = "64"
    os.environ["DEMO_SEED"] = "true"

    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = "fin_deep_research_test_auto_vector"

    import app.core.config as config
    import app.tools.embeddings as embeddings
    import app.tools.vector_qdrant as vector_qdrant
    import app.graph.nodes.retriever as retriever

    importlib.reload(config)
    importlib.reload(embeddings)
    importlib.reload(vector_qdrant)
    importlib.reload(retriever)

    state = {
        "original_query": "CATL battery supplier",
        "sub_queries": [],
        "gathered_contexts": [],
        "report_draft": None,
        "current_iteration": 0,
        "messages": [],
    }

    out = await retriever.retriever_node(state)
    contexts = out.get("gathered_contexts") or []
    assert any(str(c.source).startswith("qdrant:") for c in contexts)

