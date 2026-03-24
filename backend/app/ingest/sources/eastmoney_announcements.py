from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


_EASTMONEY_LIST_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
_EASTMONEY_DETAIL_URL = "https://np-cnotice-stock.eastmoney.com/api/content/ann"


# Eastmoney's "公告大全" f_node mapping (see AKShare stock_notice_report implementation).
_CATEGORY_GROUP_TO_F_NODE: dict[str, str] = {
    "全部": "0",
    "财务报告": "1",
    "融资公告": "2",
    "风险提示": "3",
    "信息变更": "4",
    "重大事项": "5",
    "资产重组": "6",
    "持股变动": "7",
}


@dataclass(frozen=True)
class NoticeListItem:
    art_code: str
    title: str
    notice_date: dt.date
    display_time_raw: str
    stock_code: str
    stock_name: str
    column_name: str
    category_group: str


@dataclass(frozen=True)
class NoticeDetail:
    art_code: str
    notice_title: str
    notice_date: dt.date
    stock_name: str
    notice_content: str
    pdf_url: Optional[str]


def _parse_date(value: str) -> dt.date:
    """
    Eastmoney uses strings like "2026-03-14 00:00:00" for dates.
    """
    v = (value or "").strip()
    if not v:
        raise ValueError("missing date value")
    # Keep permissive parsing: take the first 10 chars (YYYY-MM-DD).
    return dt.date.fromisoformat(v[:10])


def canonical_pdf_url(url: str | None) -> str | None:
    """
    Eastmoney PDF URLs often include a query suffix like "?<ts>.pdf". Strip it.
    """
    if not url:
        return None
    u = str(url).strip()
    if not u:
        return None
    return u.split("?", 1)[0]


def parse_notice_list_response(
    data_json: Dict[str, Any], *, category_group: str
) -> List[NoticeListItem]:
    data = (data_json or {}).get("data") or {}
    items = data.get("list") or []

    out: List[NoticeListItem] = []
    for it in items:
        art_code = (it or {}).get("art_code") or ""
        title = (it or {}).get("title") or ""
        notice_date = _parse_date((it or {}).get("notice_date") or "")
        display_time_raw = (it or {}).get("display_time") or ""

        codes = (it or {}).get("codes") or []
        code0 = codes[0] if isinstance(codes, list) and codes else {}
        stock_code = (code0 or {}).get("stock_code") or ""
        stock_name = (code0 or {}).get("short_name") or ""

        columns = (it or {}).get("columns") or []
        col0 = columns[0] if isinstance(columns, list) and columns else {}
        column_name = (col0 or {}).get("column_name") or ""

        if not art_code:
            continue

        out.append(
            NoticeListItem(
                art_code=str(art_code),
                title=str(title),
                notice_date=notice_date,
                display_time_raw=str(display_time_raw),
                stock_code=str(stock_code),
                stock_name=str(stock_name),
                column_name=str(column_name),
                category_group=str(category_group),
            )
        )
    return out


def parse_notice_detail_response(data_json: Dict[str, Any]) -> NoticeDetail:
    data = (data_json or {}).get("data") or {}

    art_code = str(data.get("art_code") or "").strip()
    if not art_code:
        raise ValueError("missing art_code in notice detail response")

    notice_title = str(data.get("notice_title") or "")
    notice_date = _parse_date(str(data.get("notice_date") or ""))
    stock_name = str(data.get("short_name") or "")
    notice_content = str(data.get("notice_content") or "")

    attach_type = str(data.get("attach_type") or "").strip()
    attach_url_web = canonical_pdf_url(data.get("attach_url_web"))
    pdf_url = attach_url_web if attach_type == "0" else None

    return NoticeDetail(
        art_code=art_code,
        notice_title=notice_title,
        notice_date=notice_date,
        stock_name=stock_name,
        notice_content=notice_content,
        pdf_url=pdf_url,
    )


def build_list_params(
    *,
    stock_code: str,
    date: dt.date,
    category_group: str,
    page_size: int = 100,
    page_index: int = 1,
) -> Dict[str, str]:
    """
    Build Eastmoney listing API params.
    NOTE: "stock_list" expects the numeric 6-digit code (no SH/SZ prefix) for this endpoint.
    """
    f_node = _CATEGORY_GROUP_TO_F_NODE.get(category_group)
    if not f_node:
        raise ValueError(f"Unknown category_group: {category_group}")

    day = date.isoformat()
    return {
        "sr": "-1",
        "page_size": str(page_size),
        "page_index": str(page_index),
        "ann_type": "A",
        "client_source": "web",
        "f_node": f_node,
        "s_node": "0",
        "begin_time": day,
        "end_time": day,
        "stock_list": str(stock_code),
    }


def fetch_notice_list(
    *,
    stock_code: str,
    date: dt.date,
    category_group: str,
    page_size: int = 100,
    timeout_s: int = 20,
    session: Optional[requests.Session] = None,
) -> List[NoticeListItem]:
    sess = session or requests.Session()
    params = build_list_params(
        stock_code=stock_code,
        date=date,
        category_group=category_group,
        page_size=page_size,
        page_index=1,
    )
    resp = sess.get(
        _EASTMONEY_LIST_URL,
        params=params,
        timeout=timeout_s,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    return parse_notice_list_response(resp.json(), category_group=category_group)


def fetch_notice_detail(
    *,
    art_code: str,
    timeout_s: int = 20,
    session: Optional[requests.Session] = None,
) -> NoticeDetail:
    sess = session or requests.Session()
    resp = sess.get(
        _EASTMONEY_DETAIL_URL,
        params={"art_code": art_code, "client_source": "web", "page_index": 1},
        timeout=timeout_s,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    return parse_notice_detail_response(resp.json())

