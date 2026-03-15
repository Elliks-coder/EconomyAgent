import datetime as dt


def test_select_notices_dedupes_and_sorts_and_limits():
    from app.ingest.pipelines.announcements import select_notices
    from app.ingest.sources.eastmoney_announcements import NoticeListItem

    items = [
        NoticeListItem(
            art_code="AN1",
            title="t1",
            notice_date=dt.date(2026, 3, 14),
            display_time_raw="2026-03-14 10:00:00:000",
            stock_code="600519",
            stock_name="贵州茅台",
            column_name="财务报告",
            category_group="财务报告",
        ),
        # Duplicate art_code but older; should be removed
        NoticeListItem(
            art_code="AN1",
            title="t1",
            notice_date=dt.date(2026, 3, 14),
            display_time_raw="2026-03-14 09:00:00:000",
            stock_code="600519",
            stock_name="贵州茅台",
            column_name="财务报告",
            category_group="财务报告",
        ),
        NoticeListItem(
            art_code="AN2",
            title="t2",
            notice_date=dt.date(2026, 3, 14),
            display_time_raw="2026-03-14 11:00:00:000",
            stock_code="300750",
            stock_name="宁德时代",
            column_name="重大事项",
            category_group="重大事项",
        ),
    ]

    selected = select_notices(items, max_items=1)
    assert [x.art_code for x in selected] == ["AN2"]

