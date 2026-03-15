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
        title="2026年2月产销快报",
        announcement_time=dt.datetime(2026, 3, 2, 0, 0, 0),
        stock_code="002594",
        stock_name="比亚迪",
        org_id="gshk0001211",
        adjunct_url="finalpage/2026-03-02/1224989596.PDF",
    )

    def _fake_fetch_his(**kwargs):
        return [item]

    def _fake_doc_has_points(doc_id: str) -> bool:
        return False

    called = {"upserts": 0, "doc_ids": []}

    def _fake_upsert_text_chunks(**kwargs):
        called["upserts"] += 1
        called["doc_ids"].append(kwargs.get("doc_id"))
        return ["id1"]

    def _fake_download_pdf(url: str, *, dest: Path, session=None, timeout_s: int = 60):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"%PDF-1.4\n%fake\n")
        return dest

    monkeypatch.setattr(pipe, "fetch_his_announcements", _fake_fetch_his)
    monkeypatch.setattr(pipe, "doc_has_points", _fake_doc_has_points)
    monkeypatch.setattr(pipe, "upsert_text_chunks", _fake_upsert_text_chunks)
    monkeypatch.setattr(pipe, "download_cninfo_pdf", _fake_download_pdf)
    monkeypatch.setattr(pipe, "convert_pdf_to_markdown_and_tables", lambda *a, **k: ("## A\n第一段\n\n第二段", []))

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
