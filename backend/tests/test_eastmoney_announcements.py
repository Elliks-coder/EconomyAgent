import datetime as _dt


def test_parse_notice_list_response_extracts_key_fields():
    from app.ingest.sources.eastmoney_announcements import parse_notice_list_response

    sample = {
        "success": True,
        "data": {
            "total_hits": 1,
            "list": [
                {
                    "art_code": "AN202603131820555689",
                    "title": "上海合晶:测试公告标题",
                    "notice_date": "2026-03-14 00:00:00",
                    "display_time": "2026-03-13 23:00:07:296",
                    "codes": [
                        {
                            "short_name": "上海合晶",
                            "stock_code": "688584",
                        }
                    ],
                    "columns": [{"column_name": "财务报告"}],
                }
            ],
        },
    }

    items = parse_notice_list_response(sample, category_group="财务报告")
    assert len(items) == 1
    it = items[0]
    assert it.art_code == "AN202603131820555689"
    assert it.title == "上海合晶:测试公告标题"
    assert it.stock_code == "688584"
    assert it.stock_name == "上海合晶"
    assert it.column_name == "财务报告"
    assert it.category_group == "财务报告"
    assert isinstance(it.notice_date, _dt.date)


def test_parse_notice_detail_response_extracts_notice_content_and_pdf_url():
    from app.ingest.sources.eastmoney_announcements import parse_notice_detail_response

    sample = {
        "success": True,
        "data": {
            "art_code": "AN202603131820555689",
            "notice_title": "上海合晶:测试公告标题",
            "notice_date": "2026-03-14 00:00:00",
            "short_name": "上海合晶",
            "notice_content": "第一段\n\n第二段",
            "attach_type": "0",
            "attach_url_web": "https://pdf.dfcfw.com/pdf/H2_AN202603131820555689_1.pdf?1773442871000.pdf",
        },
    }

    d = parse_notice_detail_response(sample)
    assert d.art_code == "AN202603131820555689"
    assert d.notice_title == "上海合晶:测试公告标题"
    assert d.stock_name == "上海合晶"
    assert d.notice_content.strip().startswith("第一段")
    assert d.pdf_url == "https://pdf.dfcfw.com/pdf/H2_AN202603131820555689_1.pdf"
    assert isinstance(d.notice_date, _dt.date)

