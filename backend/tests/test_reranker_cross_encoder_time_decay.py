import importlib
import os


def test_reranker_cross_encoder_then_time_decay(monkeypatch):
    """
    Pipeline: RRF coarse candidates -> Cross-Encoder rerank -> time decay -> final topN.

    We monkeypatch the cross-encoder scorer to keep tests deterministic and avoid
    downloading large HF models.
    """
    os.environ["CROSS_ENCODER_ENABLED"] = "true"
    os.environ["RERANK_TIME_DECAY_LAMBDA"] = "0.1"
    os.environ["RERANK_TIME_DECAY_TODAY"] = "2026-03-17"
    os.environ["RERANK_CANDIDATES_N"] = "10"
    os.environ["FINAL_CONTEXT_TOP_N"] = "5"

    import app.core.config as config
    import app.utils.reranker as reranker

    importlib.reload(config)
    importlib.reload(reranker)

    from app.graph.state import RetrievedContext

    # Two docs where Cross-Encoder slightly prefers the older one, but time decay
    # should make the newer one win.
    ctxs = [
        RetrievedContext(
            content="old doc",
            source="qdrant:dense:col:1",
            score=0.90,
            published_at="2026-03-01",
        ),
        RetrievedContext(
            content="new doc",
            source="qdrant:dense:col:2",
            score=0.80,
            published_at="2026-03-16",
        ),
    ]

    def _fake_scores(query: str, docs: list[str]) -> list[float]:
        assert query == "test query"
        # docs order follows the RRF candidate order (old first, new second).
        assert docs == ["old doc", "new doc"]
        return [0.9, 0.8]

    monkeypatch.setattr(reranker, "_cross_encoder_scores", _fake_scores)

    out = reranker.rerank_contexts(ctxs, "test query")
    assert len(out) == 2
    assert out[0].source == "qdrant:dense:col:2"
    assert float(out[0].score) > float(out[1].score)

