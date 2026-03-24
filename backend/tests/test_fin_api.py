from __future__ import annotations

from types import SimpleNamespace

import pandas as pd


def test_fin_api_resolves_gold_query_to_history_without_info_call(monkeypatch):
    import app.tools.fin_api as fin_api

    calls = {"info": 0, "download": 0, "alpha": 0}

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        @property
        def info(self):
            calls["info"] += 1
            raise AssertionError("yfinance info should not be called for commodity queries")

        @property
        def fast_info(self):
            return {"lastPrice": 2031.5}

    def fake_download(symbol, *args, **kwargs):
        calls["download"] += 1
        assert symbol == "GC=F"
        return pd.DataFrame(
            {"Close": [2000.0, 2010.0, 2031.5]},
            index=pd.to_datetime(["2025-03-01", "2025-06-01", "2026-03-01"]),
        )

    def fake_get(*args, **kwargs):
        calls["alpha"] += 1
        raise AssertionError("Alpha Vantage should not be called for gold queries")

    monkeypatch.setattr(fin_api, "yf", SimpleNamespace(Ticker=FakeTicker, download=fake_download))
    monkeypatch.setattr(fin_api.requests, "get", fake_get)

    data = fin_api.get_combined_fin_info(
        "在最近一段时间内（例如过去一年），黄金的价格走势是怎样的？特别关注任何可能与美伊关系相关的波动。"
    )

    assert data["symbol"] == "GC=F"
    assert data["asset_type"] == "commodity"
    assert data["currentPrice"] == 2031.5
    assert "过去 1 年" in data["trend_summary"]
    assert calls["info"] == 0
    assert calls["download"] == 1
    assert calls["alpha"] == 0


def test_fin_api_skips_unresolved_free_text_without_hitting_remote_apis(monkeypatch):
    import app.tools.fin_api as fin_api

    class FakeTicker:
        def __init__(self, symbol: str):
            raise AssertionError("Ticker should not be constructed for unresolved natural language queries")

    def fail_download(*args, **kwargs):
        raise AssertionError("download should not be called")

    def fail_get(*args, **kwargs):
        raise AssertionError("Alpha Vantage should not be called")

    monkeypatch.setattr(fin_api, "yf", SimpleNamespace(Ticker=FakeTicker, download=fail_download))
    monkeypatch.setattr(fin_api.requests, "get", fail_get)

    data = fin_api.get_combined_fin_info("请分析公司最近的战略布局")

    assert data == {}


def test_fin_api_does_not_treat_ai_chip_query_as_ticker(monkeypatch):
    import app.tools.fin_api as fin_api

    calls = {"download": 0, "alpha": 0}

    class FakeTicker:
        def __init__(self, symbol: str):
            raise AssertionError("Ticker should not be constructed for AI chip queries")

    def fail_download(*args, **kwargs):
        calls["download"] += 1
        raise AssertionError("download should not be called for AI chip queries")

    def fail_get(*args, **kwargs):
        calls["alpha"] += 1
        raise AssertionError("Alpha Vantage should not be called for AI chip queries")

    monkeypatch.setattr(fin_api, "yf", SimpleNamespace(Ticker=FakeTicker, download=fail_download))
    monkeypatch.setattr(fin_api.requests, "get", fail_get)

    data = fin_api.get_combined_fin_info("基于现有信息，预测AI芯片市场竞争格局的未来发展趋势。")

    assert data == {}
    assert calls["download"] == 0
    assert calls["alpha"] == 0


def test_fin_api_does_not_treat_natural_language_words_as_tickers(monkeypatch):
    import app.tools.fin_api as fin_api

    calls = {"download": 0, "alpha": 0}

    class FakeTicker:
        def __init__(self, symbol: str):
            raise AssertionError("Ticker should not be constructed for natural-language sentences")

    def fail_download(*args, **kwargs):
        calls["download"] += 1
        raise AssertionError("download should not be called for natural-language sentences")

    def fail_get(*args, **kwargs):
        calls["alpha"] += 1
        raise AssertionError("Alpha Vantage should not be called for natural-language sentences")

    monkeypatch.setattr(fin_api, "yf", SimpleNamespace(Ticker=FakeTicker, download=fail_download))
    monkeypatch.setattr(fin_api.requests, "get", fail_get)

    data = fin_api.get_combined_fin_info("Analyze strategic risks facing BYD in 2025, including tariffs and price wars.")

    assert data == {}
    assert calls["download"] == 0
    assert calls["alpha"] == 0
