from pathlib import Path
import datetime as dt


def test_ingest_cli_dispatches_to_announcements_pipeline(monkeypatch):
    import app.ingest.cli as cli
    from app.ingest.entities.company_registry import CompanyRegistry

    called = {"ran": False}

    def _fake_load_registry(path):
        return CompanyRegistry(code_to_name={"300750": "宁德时代"})

    def _fake_ingest(**kwargs):
        called["ran"] = True
        assert kwargs["max_items"] == 3
        assert kwargs["skip_pdf"] is True
        assert kwargs["categories"] == ["财务报告"]
        assert kwargs["stock_codes"] == ["300750", "600519"]
        return {"ingested_docs": 0, "errors": 0, "selected_notices": 0, "skipped_existing": 0, "table_rows": 0}

    monkeypatch.setattr(cli, "load_company_registry_from_json", _fake_load_registry)
    monkeypatch.setattr(cli, "ingest_a_share_announcements_for_date", _fake_ingest)

    fixture = Path(__file__).resolve().parent / "fixtures" / "top50_sample.json"
    code = cli.main(
        [
            "announcements",
            "--date",
            "2026-03-14",
            "--stocks-file",
            str(fixture),
            "--categories",
            "财务报告",
            "--max-items",
            "3",
            "--skip-pdf",
        ]
    )
    assert code == 0
    assert called["ran"] is True


def test_ingest_cli_dispatches_to_cninfo_pipeline(monkeypatch):
    import app.ingest.cli as cli
    from app.ingest.entities.company_registry import CompanyRegistry

    called = {"ran": False}

    def _fake_load_registry(path):
        return CompanyRegistry(code_to_name={"002594": "比亚迪", "300750": "宁德时代"})

    def _fake_ingest(**kwargs):
        called["ran"] = True
        assert kwargs["start_date"] == dt.date(2025, 1, 1)
        assert kwargs["end_date"] == dt.date(2026, 3, 15)
        assert kwargs["per_company_limit"] == 2
        assert kwargs["global_limit"] == 5
        assert kwargs["skip_pdf"] is True
        assert kwargs["stock_codes"] == ["002594", "300750"]
        assert kwargs["special_limits"] == {"002594": 7}
        return {
            "ingested_docs": 0,
            "errors": 0,
            "selected_notices": 0,
            "skipped_existing": 0,
            "table_rows": 0,
            "error_samples": [],
        }

    monkeypatch.setattr(cli, "load_company_registry_from_json", _fake_load_registry)
    monkeypatch.setattr(cli, "ingest_cninfo_disclosures", _fake_ingest)

    fixture = Path(__file__).resolve().parent / "fixtures" / "tech_sample.json"
    code = cli.main(
        [
            "cninfo",
            "--start-date",
            "2025-01-01",
            "--end-date",
            "2026-03-15",
            "--stocks-file",
            str(fixture),
            "--per-company",
            "2",
            "--global-max",
            "5",
            "--byd-limit",
            "7",
            "--skip-pdf",
        ]
    )
    assert code == 0
    assert called["ran"] is True


def test_ingest_cli_seeds_tech_companies_into_neo4j(monkeypatch):
    import app.ingest.cli as cli

    called = {"schema": 0, "companies": []}

    class _FakeNeo4jStore:
        @staticmethod
        def ensure_schema():
            called["schema"] += 1

        @staticmethod
        def upsert_company(*, name: str, code: str | None = None, tags=None, props=None):
            called["companies"].append((name, code))
            return "k"

    monkeypatch.setattr(cli, "neo4j_store", _FakeNeo4jStore)

    fixture = Path(__file__).resolve().parent / "fixtures" / "tech_master_sample.json"
    code = cli.main(["graph-seed-tech", "--companies-file", str(fixture)])
    assert code == 0
    assert called["schema"] == 1
    assert ("腾讯", "00700") in called["companies"]
    assert ("华为", None) in called["companies"]
    assert ("比亚迪", "002594") in called["companies"]


def test_ingest_cli_dispatches_to_graph_backfill_pipeline(monkeypatch):
    import app.ingest.cli as cli

    called = {"ran": False}

    def _fake_backfill(*, max_docs: int, sources=None):
        called["ran"] = True
        assert int(max_docs) == 123
        return {"backfilled_docs": 0}

    monkeypatch.setattr(cli, "backfill_neo4j_from_qdrant", _fake_backfill)

    code = cli.main(["graph-backfill-qdrant", "--max-docs", "123"])
    assert code == 0
    assert called["ran"] is True


def test_ingest_cli_dispatches_to_graph_relation_extract_pipeline(monkeypatch):
    import app.ingest.cli as cli

    called = {"ran": False}

    def _fake_extract(*, max_points: int, sources=None, min_confidence: float, model=None, **kwargs):
        called["ran"] = True
        assert int(max_points) == 321
        assert sources == ["cninfo"]
        assert float(min_confidence) == 0.7
        assert model == "qwen3.5-flash"
        assert int(kwargs.get("llm_workers")) == 4
        assert float(kwargs.get("llm_timeout_s")) == 90.0
        assert int(kwargs.get("max_llm_calls")) == 0
        assert int(kwargs.get("max_chunks_per_doc")) == 2
        assert bool(kwargs.get("verbose")) is False
        return {"ingested_relations": 0}

    monkeypatch.setattr(cli, "extract_relations_to_neo4j_from_qdrant", _fake_extract)

    code = cli.main(
        [
            "graph-extract-relations-qdrant",
            "--max-points",
            "321",
            "--sources",
            "cninfo",
            "--min-confidence",
            "0.7",
            "--model",
            "qwen3.5-flash",
        ]
    )
    assert code == 0
    assert called["ran"] is True


def test_ingest_cli_dispatches_to_qdrant_backfill_bm25(monkeypatch):
    import app.ingest.cli as cli

    called = {"ran": False}

    def _fake_backfill(**kwargs):
        called["ran"] = True
        assert kwargs["src_collection"] == "a"
        assert kwargs["dst_collection"] == "b"
        assert kwargs["batch_size"] == 123
        assert kwargs["limit"] == 0
        return {"copied": 0}

    monkeypatch.setattr(cli, "backfill_qdrant_bm25", _fake_backfill)
    code = cli.main(["qdrant-backfill-bm25", "--src", "a", "--dst", "b", "--batch-size", "123"])
    assert code == 0
    assert called["ran"] is True
