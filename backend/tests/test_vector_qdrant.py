import os
import importlib
import uuid


def test_qdrant_vector_search_returns_demo_results():
    # Force local deterministic embeddings for tests (no external API calls).
    os.environ["EMBEDDINGS_MODE"] = "local"
    os.environ["LOCAL_EMBEDDINGS_DIM"] = "64"
    os.environ["DEMO_SEED"] = "true"

    # Use dedicated test collection so we don't interfere with real data.
    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = f"fin_deep_research_test_{uuid.uuid4().hex[:8]}"

    import app.core.config as config
    import app.tools.embeddings as embeddings
    import app.tools.vector_qdrant as vector_qdrant

    importlib.reload(config)
    importlib.reload(embeddings)
    importlib.reload(vector_qdrant)

    results = vector_qdrant.search_vector("CATL battery supplier", max_results=5)
    assert isinstance(results, list)
    assert len(results) > 0
    assert all(isinstance(r.get("content"), str) and r.get("content") for r in results)
    assert all(isinstance(r.get("source"), str) and r.get("source") for r in results)
    assert all(isinstance(r.get("score"), float) for r in results)
    assert any(str(r.get("source") or "").startswith("qdrant:dense:") for r in results)
    assert any(str(r.get("source") or "").startswith("qdrant:bm25:") for r in results)
