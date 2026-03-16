from app.graph.state import RetrievedContext
from app.utils.reranker import rerank_contexts


def test_rrf_fuses_duplicates_higher():
    q = "tesla"
    ctxs = [
        RetrievedContext(content="A", source="qdrant:dense:col:1", score=0.99),
        RetrievedContext(content="A2", source="qdrant:bm25:col:1", score=0.50),
        RetrievedContext(content="B", source="web:https://example.com/b", score=0.80),
    ]
    out = rerank_contexts(ctxs, q)
    assert len(out) == 2
    assert out[0].source.startswith("qdrant:")

