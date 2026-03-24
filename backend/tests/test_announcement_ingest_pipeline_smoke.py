import datetime as dt


def test_announcement_ingest_pipeline_ingests_notice_content_without_pdf(monkeypatch):
    import app.ingest.pipelines.a_share_announcements_ingest as pipe
    from app.ingest.sources.eastmoney_announcements import NoticeDetail, NoticeListItem

    notices = [
        NoticeListItem(
            art_code="AN_TEST_PIPE_1",
            title="测试公告标题",
            notice_date=dt.date(2026, 3, 14),
            display_time_raw="2026-03-14 11:00:00:000",
            stock_code="688584",
            stock_name="上海合晶",
            column_name="财务报告",
            category_group="财务报告",
        )
    ]

    def _fake_fetch_list(**kwargs):
        return notices

    def _fake_fetch_detail(**kwargs):
        return NoticeDetail(
            art_code="AN_TEST_PIPE_1",
            notice_title="测试公告标题",
            notice_date=dt.date(2026, 3, 14),
            stock_name="上海合晶",
            notice_content="第一段\n\n第二段",
            pdf_url=None,
        )

    called = {"upserts": 0}

    def _fake_doc_has_chunk_kind(doc_id: str, chunk_kind: str) -> bool:
        return False

    def _fake_upsert_text_chunks(**kwargs):
        called["upserts"] += 1
        assert kwargs["doc_id"] == "AN_TEST_PIPE_1"
        assert kwargs["title"] == "测试公告标题"
        assert kwargs["payload_common"]["stock_code"] == "688584"
        return ["id1", "id2"]

    monkeypatch.setattr(pipe, "fetch_notice_list", _fake_fetch_list)
    monkeypatch.setattr(pipe, "fetch_notice_detail", _fake_fetch_detail)
    monkeypatch.setattr(pipe, "doc_has_chunk_kind", _fake_doc_has_chunk_kind)
    monkeypatch.setattr(pipe, "upsert_text_chunks", _fake_upsert_text_chunks)

    stats = pipe.ingest_a_share_announcements_for_date(
        date=dt.date(2026, 3, 14),
        stock_codes=["688584"],
        categories=["财务报告"],
        max_items=10,
        skip_pdf=True,
    )

    assert stats["ingested_docs"] == 1
    assert called["upserts"] >= 1


def test_announcement_ingest_pipeline_does_not_skip_pdf_when_notice_content_already_exists(monkeypatch):
    """
    Regression test: if a doc was ingested previously with --skip-pdf (notice_content only),
    a later run without --skip-pdf should still ingest the PDF markdown.
    """
    import app.ingest.pipelines.a_share_announcements_ingest as pipe
    from app.ingest.sources.eastmoney_announcements import NoticeDetail, NoticeListItem

    notices = [
        NoticeListItem(
            art_code="AN_TEST_PIPE_UPGRADE_1",
            title="测试公告标题升级",
            notice_date=dt.date(2026, 3, 14),
            display_time_raw="2026-03-14 11:00:00:000",
            stock_code="688584",
            stock_name="上海合晶",
            column_name="财务报告",
            category_group="财务报告",
        )
    ]

    monkeypatch.setattr(pipe, "fetch_notice_list", lambda **k: notices)
    monkeypatch.setattr(
        pipe,
        "fetch_notice_detail",
        lambda **k: NoticeDetail(
            art_code="AN_TEST_PIPE_UPGRADE_1",
            notice_title="测试公告标题升级",
            notice_date=dt.date(2026, 3, 14),
            stock_name="上海合晶",
            notice_content="第一段\n\n第二段",
            pdf_url="https://pdf.dfcfw.com/pdf/demo.pdf",
        ),
    )

    # Simulate: notice_content points already exist in Qdrant.
    monkeypatch.setattr(
        pipe,
        "doc_has_chunk_kind",
        lambda doc_id, kind: kind == "notice_content",
    )

    called = {"upserts": 0}

    def _fake_upsert_text_chunks(**kwargs):
        called["upserts"] += 1
        return ["id1"]

    def _fake_download_pdf(url: str, *, dest, session=None, timeout_s: int = 60):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"%PDF-1.4\n%fake\n")
        return dest

    monkeypatch.setattr(pipe, "upsert_text_chunks", _fake_upsert_text_chunks)
    monkeypatch.setattr(pipe, "download_pdf", _fake_download_pdf)
    monkeypatch.setattr(pipe, "convert_pdf_to_markdown_and_tables", lambda *a, **k: ("## A\n第一段\n\n第二段", []))

    stats = pipe.ingest_a_share_announcements_for_date(
        date=dt.date(2026, 3, 14),
        stock_codes=["688584"],
        categories=["财务报告"],
        max_items=10,
        skip_pdf=False,
    )

    assert stats["selected_notices"] == 1
    assert stats["ingested_docs"] == 1
    assert called["upserts"] >= 1


def test_announcement_ingest_pipeline_keeps_text_when_pdf_fails(monkeypatch):
    import app.ingest.pipelines.a_share_announcements_ingest as pipe
    from app.ingest.sources.eastmoney_announcements import NoticeDetail, NoticeListItem

    notices = [
        NoticeListItem(
            art_code="AN_TEST_PIPE_2",
            title="测试公告标题2",
            notice_date=dt.date(2026, 3, 14),
            display_time_raw="2026-03-14 11:00:00:000",
            stock_code="688584",
            stock_name="上海合晶",
            column_name="财务报告",
            category_group="财务报告",
        )
    ]

    def _fake_fetch_list(**kwargs):
        return notices

    def _fake_fetch_detail(**kwargs):
        return NoticeDetail(
            art_code="AN_TEST_PIPE_2",
            notice_title="测试公告标题2",
            notice_date=dt.date(2026, 3, 14),
            stock_name="上海合晶",
            notice_content="第一段\n\n第二段",
            pdf_url="https://pdf.dfcfw.com/pdf/demo.pdf",
        )

    def _fake_doc_has_chunk_kind(doc_id: str, chunk_kind: str) -> bool:
        return False

    called = {"upserts": 0}

    def _fake_upsert_text_chunks(**kwargs):
        called["upserts"] += 1
        return ["id1"]

    def _fake_download_pdf(*args, **kwargs):
        raise RuntimeError("pdf download failed")

    monkeypatch.setattr(pipe, "fetch_notice_list", _fake_fetch_list)
    monkeypatch.setattr(pipe, "fetch_notice_detail", _fake_fetch_detail)
    monkeypatch.setattr(pipe, "doc_has_chunk_kind", _fake_doc_has_chunk_kind)
    monkeypatch.setattr(pipe, "upsert_text_chunks", _fake_upsert_text_chunks)
    monkeypatch.setattr(pipe, "download_pdf", _fake_download_pdf)

    stats = pipe.ingest_a_share_announcements_for_date(
        date=dt.date(2026, 3, 14),
        stock_codes=["688584"],
        categories=["财务报告"],
        max_items=10,
        skip_pdf=False,
    )

    assert stats["ingested_docs"] == 1
    assert stats["errors"] == 1
    assert called["upserts"] >= 1


def test_announcement_ingest_pipeline_records_error_samples_on_upsert_failure(monkeypatch):
    import app.ingest.pipelines.a_share_announcements_ingest as pipe
    from app.ingest.sources.eastmoney_announcements import NoticeDetail, NoticeListItem

    notices = [
        NoticeListItem(
            art_code="AN_TEST_PIPE_3",
            title="测试公告标题3",
            notice_date=dt.date(2026, 3, 14),
            display_time_raw="2026-03-14 11:00:00:000",
            stock_code="688584",
            stock_name="上海合晶",
            column_name="财务报告",
            category_group="财务报告",
        )
    ]

    def _fake_fetch_list(**kwargs):
        return notices

    def _fake_fetch_detail(**kwargs):
        return NoticeDetail(
            art_code="AN_TEST_PIPE_3",
            notice_title="测试公告标题3",
            notice_date=dt.date(2026, 3, 14),
            stock_name="上海合晶",
            notice_content="第一段\n\n第二段",
            pdf_url=None,
        )

    def _fake_doc_has_chunk_kind(doc_id: str, chunk_kind: str) -> bool:
        return False

    def _fake_upsert_text_chunks(**kwargs):
        raise ValueError("embedding/key missing")

    monkeypatch.setattr(pipe, "fetch_notice_list", _fake_fetch_list)
    monkeypatch.setattr(pipe, "fetch_notice_detail", _fake_fetch_detail)
    monkeypatch.setattr(pipe, "doc_has_chunk_kind", _fake_doc_has_chunk_kind)
    monkeypatch.setattr(pipe, "upsert_text_chunks", _fake_upsert_text_chunks)

    stats = pipe.ingest_a_share_announcements_for_date(
        date=dt.date(2026, 3, 14),
        stock_codes=["688584"],
        categories=["财务报告"],
        max_items=10,
        skip_pdf=True,
    )

    assert stats["ingested_docs"] == 0
    assert stats["errors"] == 1
    assert stats.get("error_samples"), "expected error_samples to help diagnose ingestion failures"
    assert "AN_TEST_PIPE_3" in stats["error_samples"][0]
    assert "embedding/key missing" in stats["error_samples"][0]
