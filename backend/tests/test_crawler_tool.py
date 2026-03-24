from __future__ import annotations

import importlib
import requests


def test_crawl_web_fetches_candidate_pages_and_extracts_text(monkeypatch):
    import app.tools.crawler as crawler

    importlib.reload(crawler)

    monkeypatch.setattr(
        crawler,
        "search_web",
        lambda query, max_results=3: [
            {
                "url": "https://example.com/byd-strategy",
                "score": 0.92,
                "published_date": "2026-03-18",
            }
        ],
    )

    class FakeResponse:
        status_code = 200
        text = """
        <html>
          <head>
            <title>BYD Strategy</title>
            <meta name='article:published_time' content='2026-03-18' />
          </head>
          <body>
            <article>
              <h1>BYD Strategy</h1>
              <p>BYD is accelerating overseas expansion in Europe.</p>
              <p>Battery technology remains a strategic priority.</p>
            </article>
          </body>
        </html>
        """

        def raise_for_status(self):
            return None

    monkeypatch.setattr(crawler.requests, "get", lambda *args, **kwargs: FakeResponse())

    results = crawler.crawl_web("BYD 2025 strategy", max_results=2)

    assert len(results) == 1
    assert results[0]["source"] == "https://example.com/byd-strategy"
    assert "overseas expansion" in results[0]["content"]
    assert "Battery technology" in results[0]["content"]
    assert results[0]["published_at"] == "2026-03-18"


def test_crawl_web_skips_invalid_tls_pages_and_continues(monkeypatch):
    import app.tools.crawler as crawler

    importlib.reload(crawler)

    monkeypatch.setattr(
        crawler,
        "search_web",
        lambda query, max_results=3: [
            {
                "url": "https://bad-cert.example.com",
                "score": 0.7,
            },
            {
                "url": "https://example.com/byd-risk",
                "score": 0.88,
                "published_date": "2026-03-18",
            },
        ],
    )

    class FakeResponse:
        status_code = 200
        text = """
        <html>
          <head><title>BYD Risk</title></head>
          <body><article><p>BYD faces overseas competition and tariff risk.</p></article></body>
        </html>
        """

        def raise_for_status(self):
            return None

    def fake_get(url, *args, **kwargs):
        if "bad-cert" in url:
            raise requests.exceptions.SSLError("certificate verify failed")
        return FakeResponse()

    monkeypatch.setattr(crawler.requests, "get", fake_get)

    results = crawler.crawl_web("BYD risk", max_results=2)

    assert len(results) == 1
    assert results[0]["source"] == "https://example.com/byd-risk"
