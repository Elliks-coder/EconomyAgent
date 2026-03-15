import datetime as dt


def test_cninfo_fetch_org_id_map_reads_szse_stock_json():
    import app.ingest.sources.cninfo_disclosure as cn

    class _Resp:
        def __init__(self, obj):
            self._obj = obj

        def raise_for_status(self):
            return None

        def json(self):
            return self._obj

    class _Sess:
        def get(self, url, timeout=None, headers=None):
            assert url.endswith("/new/data/szse_stock.json")
            return _Resp(
                {
                    "stockList": [
                        {"code": "002594", "orgId": "gshk0001211"},
                        {"code": "300750", "orgId": "foo"},
                    ]
                }
            )

    m = cn.fetch_szse_org_id_map(session=_Sess())
    assert m["002594"] == "gshk0001211"
    assert m["300750"] == "foo"


def test_cninfo_fetch_his_announcements_builds_payload_and_parses_items():
    import app.ingest.sources.cninfo_disclosure as cn

    class _Resp:
        def __init__(self, obj):
            self._obj = obj

        def raise_for_status(self):
            return None

        def json(self):
            return self._obj

    class _Sess:
        def __init__(self):
            self.posts = []

        def get(self, url, timeout=None, headers=None):
            # orgId lookup
            return _Resp({"stockList": [{"code": "002594", "orgId": "gshk0001211"}]})

        def post(self, url, data=None, params=None, timeout=None, headers=None):
            assert url.endswith("/new/hisAnnouncement/query")
            payload = data or params or {}
            self.posts.append(payload)
            assert payload["stock"] == "002594,gshk0001211"
            assert payload["seDate"] == "2025-01-01~2026-03-15"
            assert payload["tabName"] == "fulltext"
            assert payload["column"] == "szse"

            # One disclosure item
            return _Resp(
                {
                    "totalAnnouncement": 1,
                    "announcements": [
                        {
                            "secCode": "002594",
                            "secName": "比亚迪",
                            "orgId": "gshk0001211",
                            "announcementId": "1224989596",
                            "announcementTitle": "2026年2月产销快报",
                            "announcementTime": 1772380800000,
                            "adjunctUrl": "finalpage/2026-03-02/1224989596.PDF",
                            "adjunctType": "PDF",
                        }
                    ],
                }
            )

    sess = _Sess()
    items = cn.fetch_his_announcements(
        stock_code="002594",
        start_date=dt.date(2025, 1, 1),
        end_date=dt.date(2026, 3, 15),
        session=sess,
        page_size=30,
        max_pages=1,
    )

    assert len(items) == 1
    it = items[0]
    assert it.announcement_id == "1224989596"
    assert it.stock_code == "002594"
    assert it.stock_name == "比亚迪"
    assert it.org_id == "gshk0001211"
    assert it.title == "2026年2月产销快报"
    assert it.pdf_url == "http://static.cninfo.com.cn/finalpage/2026-03-02/1224989596.PDF"
    assert "announcementId=1224989596" in it.detail_url
    assert it.notice_date.isoformat() == "2026-03-02"

