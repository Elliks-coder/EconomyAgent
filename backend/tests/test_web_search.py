from __future__ import annotations


def test_search_web_uses_fast_search_settings(monkeypatch):
    import app.tools.web_search as web_search

    calls = {}

    class FakeClient:
        def search(self, **kwargs):
            calls.update(kwargs)
            return {"results": [{"content": "result", "url": "https://example.com", "score": 0.9}]}

    monkeypatch.setattr(web_search, "_get_client", lambda: FakeClient())

    results = web_search.search_web("AI chip market", max_results=2)

    assert results
    assert calls["query"] == "AI chip market"
    assert calls["max_results"] == 2
    assert calls["search_depth"] in {"fast", "basic"}
    assert float(calls["timeout"]) == float(web_search.settings.WEB_SEARCH_TIMEOUT_SECONDS)


def test_search_web_truncates_overlong_query_before_provider_call(monkeypatch):
    import app.tools.web_search as web_search

    calls = {}

    class FakeClient:
        def search(self, **kwargs):
            calls.update(kwargs)
            return {"results": []}

    monkeypatch.setattr(web_search, "_get_client", lambda: FakeClient())

    long_query = (
        "识别并对比宁德时代与比亚迪2025年面临的主要风险，包括："
        + ("地缘政治风险 供应链风险 技术风险 竞争风险 监管风险 " * 80)
    )
    web_search.search_web(long_query, max_results=3)

    assert len(calls["query"]) <= 400
    assert "\n" not in calls["query"]
