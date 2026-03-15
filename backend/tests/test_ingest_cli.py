from pathlib import Path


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

