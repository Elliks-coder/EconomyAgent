import datetime as dt
from pathlib import Path
import shutil


def test_cninfo_ingest_pipeline_upserts_pdf_markdown_chunks(monkeypatch):
    import app.ingest.pipelines.cninfo_disclosure_ingest as pipe
    from app.ingest.sources.cninfo_disclosure import CninfoDisclosureItem

    data_dir = Path(__file__).resolve().parents[1] / "data" / "tmp_test_cninfo"
    try:
        shutil.rmtree(data_dir, ignore_errors=True)
    except Exception:
        pass

    item = CninfoDisclosureItem(
        announcement_id="1224989596",
        title="2026年产销快报",
        announcement_time=dt.datetime(2026, 3, 2, 0, 0, 0),
        stock_code="002594",
        stock_name="比亚迪",
        org_id="gshk0001211",
        adjunct_url="finalpage/2026-03-02/1224989596.PDF",
    )

    monkeypatch.setattr(pipe, "fetch_his_announcements", lambda **k: [item])
    monkeypatch.setattr(pipe, "doc_has_chunk_kind", lambda doc_id, kind: False)

    called = {"upserts": 0, "doc_ids": []}

    def _fake_upsert_text_chunks(**kwargs):
        called["upserts"] += 1
        called["doc_ids"].append(kwargs.get("doc_id"))
        return ["id1"]

    def _fake_download_pdf(url: str, *, dest: Path, session=None, timeout_s: int = 60):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"%PDF-1.4\n%fake\n")
        return dest

    monkeypatch.setattr(pipe, "upsert_text_chunks", _fake_upsert_text_chunks)
    monkeypatch.setattr(pipe, "download_cninfo_pdf", _fake_download_pdf)
    monkeypatch.setattr(
        pipe,
        "convert_pdf_to_markdown_and_tables",
        lambda *a, **k: ("## A\n第一段\n\n第二段", []),
    )

    stats = pipe.ingest_cninfo_disclosures(
        start_date=dt.date(2025, 1, 1),
        end_date=dt.date(2026, 3, 15),
        stock_codes=["002594"],
        per_company_limit=20,
        global_limit=800,
        special_limits={"002594": 200},
        skip_pdf=False,
        data_dir=data_dir,
    )

    assert stats["selected_notices"] == 1
    assert stats["ingested_docs"] == 1
    assert stats["errors"] == 0
    assert called["upserts"] >= 1
    assert any(str(d).startswith("cninfo:") for d in called["doc_ids"])

    try:
        shutil.rmtree(data_dir, ignore_errors=True)
    except Exception:
        pass


def test_cninfo_ingest_pipeline_does_not_skip_pdf_when_doc_already_has_title(monkeypatch):
    """
    Regression test: if a doc was ingested previously with --skip-pdf (title-only),
    a later run without --skip-pdf should still ingest the PDF markdown.
    """
    import app.ingest.pipelines.cninfo_disclosure_ingest as pipe
    from app.ingest.sources.cninfo_disclosure import CninfoDisclosureItem

    data_dir = Path(__file__).resolve().parents[1] / "data" / "tmp_test_cninfo_upgrade"
    try:
        shutil.rmtree(data_dir, ignore_errors=True)
    except Exception:
        pass

    item = CninfoDisclosureItem(
        announcement_id="1225009999",
        title="重大投资进展公告",
        announcement_time=dt.datetime(2026, 3, 12, 0, 0, 0),
        stock_code="002594",
        stock_name="比亚迪",
        org_id="gssh002594",
        adjunct_url="finalpage/2026-03-12/1225009999.PDF",
    )

    monkeypatch.setattr(pipe, "fetch_his_announcements", lambda **k: [item])
    # Simulate: title-only points exist in Qdrant already, but PDF markdown is missing.
    monkeypatch.setattr(pipe, "doc_has_chunk_kind", lambda doc_id, kind: kind == "title")

    called = {"upserts": 0}

    def _fake_upsert_text_chunks(**kwargs):
        called["upserts"] += 1
        return ["id1"]

    def _fake_download_pdf(url: str, *, dest: Path, session=None, timeout_s: int = 60):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"%PDF-1.4\n%fake\n")
        return dest

    monkeypatch.setattr(pipe, "upsert_text_chunks", _fake_upsert_text_chunks)
    monkeypatch.setattr(pipe, "download_cninfo_pdf", _fake_download_pdf)
    monkeypatch.setattr(
        pipe,
        "convert_pdf_to_markdown_and_tables",
        lambda *a, **k: ("## A\n第一段\n\n第二段", []),
    )

    stats = pipe.ingest_cninfo_disclosures(
        start_date=dt.date(2025, 1, 1),
        end_date=dt.date(2026, 3, 15),
        stock_codes=["002594"],
        per_company_limit=20,
        global_limit=800,
        special_limits={"002594": 200},
        skip_pdf=False,
        data_dir=data_dir,
    )

    assert stats["selected_notices"] == 1
    assert stats["ingested_docs"] == 1
    assert called["upserts"] >= 1

    try:
        shutil.rmtree(data_dir, ignore_errors=True)
    except Exception:
        pass

