import datetime as dt


def _mk(
    *,
    ann_id: str,
    title: str,
    stock_code: str,
    stock_name: str = "",
    org_id: str = "org",
    t: dt.datetime | None = None,
):
    from app.ingest.sources.cninfo_disclosure import CninfoDisclosureItem

    return CninfoDisclosureItem(
        announcement_id=ann_id,
        title=title,
        announcement_time=t or dt.datetime(2026, 3, 1, 0, 0, 0),
        stock_code=stock_code,
        stock_name=stock_name or stock_code,
        org_id=org_id,
        adjunct_url="finalpage/x.pdf",
    )


def test_selection_respects_per_company_and_global_caps_and_byd_special():
    from app.ingest.pipelines.cninfo_disclosure_ingest import select_coldstart_disclosures

    items = [
        # BYD (special cap = 2)
        _mk(ann_id="b1", title="对外投资设立子公司公告", stock_code="002594", t=dt.datetime(2026, 3, 2)),
        _mk(ann_id="b2", title="董事会决议公告", stock_code="002594", t=dt.datetime(2026, 3, 1)),
        _mk(ann_id="b3", title="证券变动月报表", stock_code="002594", t=dt.datetime(2026, 2, 1)),
        # CATL (default cap = 1)
        _mk(ann_id="c1", title="签署战略合作协议公告", stock_code="300750", t=dt.datetime(2026, 3, 3)),
        _mk(ann_id="c2", title="证券变动月报表", stock_code="300750", t=dt.datetime(2026, 3, 2)),
        # SMIC (default cap = 1)
        _mk(ann_id="s1", title="重大投资项目公告", stock_code="688981", t=dt.datetime(2026, 3, 4)),
        _mk(ann_id="s2", title="证券变动月报表", stock_code="688981", t=dt.datetime(2026, 3, 1)),
    ]

    selected = select_coldstart_disclosures(
        items,
        per_company_limit=1,
        global_limit=3,
        special_limits={"002594": 2},
    )

    assert len(selected) == 3
    assert [it.announcement_id for it in selected].count("b3") == 0
    assert sum(1 for it in selected if it.stock_code == "002594") == 2
    assert sum(1 for it in selected if it.stock_code == "688981") + sum(
        1 for it in selected if it.stock_code == "300750"
    ) == 1


def test_keyword_scoring_prefers_strategic_titles():
    from app.ingest.pipelines.cninfo_disclosure_ingest import score_disclosure_title

    assert score_disclosure_title("对外投资设立子公司公告") > score_disclosure_title("证券变动月报表")
    assert score_disclosure_title("重大投资项目公告") > score_disclosure_title("H股公告（证券变动月报表）")

