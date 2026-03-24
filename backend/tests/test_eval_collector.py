import pytest


@pytest.mark.asyncio
async def test_collect_samples_allows_runner_injection_and_preserves_ids():
    from app.eval.collector import collect_samples

    async def _runner(q: str):
        return {
            "id": "will_be_overridden",
            "question": q,
            "answer": "answer",
            "contexts": ["ctx1"],
            "sources": ["s1"],
            "contexts_published_at": ["2026-03-17"],
            "latency_s": 0.01,
            "collected_at": "2026-03-17T00:00:00",
        }

    questions = [{"id": "q1", "question": "hello", "metadata": {"tag": "demo"}}]
    out = await collect_samples(questions, concurrency=2, runner=_runner)
    assert len(out) == 1
    assert out[0]["id"] == "q1"
    assert out[0]["question"] == "hello"
    assert out[0]["metadata"]["tag"] == "demo"

