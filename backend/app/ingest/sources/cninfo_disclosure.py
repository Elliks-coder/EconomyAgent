from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import requests


_CNINFO_SZSE_STOCK_JSON_URL = "http://www.cninfo.com.cn/new/data/szse_stock.json"
_CNINFO_HIS_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
_CNINFO_DETAIL_URL = "http://www.cninfo.com.cn/new/disclosure/detail"
_CNINFO_STATIC_BASE_URL = "http://static.cninfo.com.cn/"

_TZ_SH = ZoneInfo("Asia/Shanghai")


@dataclass(frozen=True)
class CninfoDisclosureItem:
    """
    One disclosure record from CNINFO (巨潮资讯) `hisAnnouncement/query`.
    """

    announcement_id: str
    title: str
    announcement_time: dt.datetime  # naive local time (Asia/Shanghai)
    stock_code: str
    stock_name: str
    org_id: str
    adjunct_url: str | None

    @property
    def notice_date(self) -> dt.date:
        return self.announcement_time.date()

    @property
    def pdf_url(self) -> Optional[str]:
        if not self.adjunct_url:
            return None
        return _CNINFO_STATIC_BASE_URL.rstrip("/") + "/" + str(self.adjunct_url).lstrip("/")

    @property
    def detail_url(self) -> str:
        # CNINFO expects `announcementTime` as a string in the query params.
        ts = self.announcement_time.strftime("%Y-%m-%d %H:%M:%S")
        return (
            f"{_CNINFO_DETAIL_URL}"
            f"?stockCode={self.stock_code}"
            f"&announcementId={self.announcement_id}"
            f"&orgId={self.org_id}"
            f"&announcementTime={ts}"
        )


_ORG_ID_CACHE: dict[str, str] | None = None


def fetch_szse_org_id_map(
    *, session: Optional[requests.Session] = None, timeout_s: int = 20
) -> Dict[str, str]:
    """
    Fetches the SZSE stock code -> orgId mapping from CNINFO.
    """
    global _ORG_ID_CACHE
    if session is None and _ORG_ID_CACHE is not None:
        return dict(_ORG_ID_CACHE)

    sess = session or requests.Session()
    resp = sess.get(
        _CNINFO_SZSE_STOCK_JSON_URL,
        timeout=timeout_s,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    data = resp.json() or {}
    items = data.get("stockList") or []

    out: dict[str, str] = {}
    for it in items:
        code = str((it or {}).get("code") or "").strip()
        org_id = str((it or {}).get("orgId") or "").strip()
        if code and org_id:
            out[code] = org_id

    if session is None:
        _ORG_ID_CACHE = dict(out)
    return out


def _format_se_date(start_date: dt.date, end_date: dt.date) -> str:
    return f"{start_date.isoformat()}~{end_date.isoformat()}"


def _parse_ms_timestamp_to_local(ms: Any) -> dt.datetime:
    """
    CNINFO uses milliseconds since epoch (UTC). We convert to Asia/Shanghai and
    drop timezone info for stable downstream handling.
    """
    v = int(ms)
    d_utc = dt.datetime.fromtimestamp(v / 1000.0, tz=dt.timezone.utc)
    return d_utc.astimezone(_TZ_SH).replace(tzinfo=None)


def _parse_disclosure_item(raw: Dict[str, Any]) -> Optional[CninfoDisclosureItem]:
    ann_id = str(raw.get("announcementId") or "").strip()
    if not ann_id:
        return None

    stock_code = str(raw.get("secCode") or "").strip()
    stock_name = str(raw.get("secName") or "").strip()
    org_id = str(raw.get("orgId") or "").strip()
    title = str(raw.get("announcementTitle") or "").strip()
    adjunct_url = raw.get("adjunctUrl")
    adjunct_url = str(adjunct_url).strip() if adjunct_url else None

    try:
        t = _parse_ms_timestamp_to_local(raw.get("announcementTime") or 0)
    except Exception:
        t = dt.datetime.min

    return CninfoDisclosureItem(
        announcement_id=ann_id,
        title=title,
        announcement_time=t,
        stock_code=stock_code,
        stock_name=stock_name,
        org_id=org_id,
        adjunct_url=adjunct_url,
    )


def fetch_his_announcements(
    *,
    stock_code: str,
    start_date: dt.date,
    end_date: dt.date,
    keyword: str = "",
    category: str = "",
    market: str = "沪深京",
    page_size: int = 30,
    max_pages: int | None = None,
    session: Optional[requests.Session] = None,
    timeout_s: int = 20,
) -> List[CninfoDisclosureItem]:
    """
    Fetch disclosures from CNINFO `hisAnnouncement/query` for a given stock code.

    Notes:
    - For A-share "沪深京", `stock` param must be "<6-digit>,<orgId>".
    - `announcementTime` is in milliseconds since epoch (UTC).
    """
    stock_code = str(stock_code or "").strip()
    if not stock_code:
        raise ValueError("stock_code is required")

    if start_date > end_date:
        raise ValueError("start_date must be <= end_date")

    column_map = {"沪深京": "szse"}
    column = column_map.get(str(market))
    if not column:
        raise ValueError(f"Unsupported market: {market}")

    sess = session or requests.Session()
    org_map = fetch_szse_org_id_map(session=sess if session is not None else None)
    org_id = str(org_map.get(stock_code) or "").strip()
    if not org_id:
        raise ValueError(f"orgId not found for stock_code={stock_code}")

    payload: Dict[str, Any] = {
        "pageNum": "1",
        "pageSize": str(int(page_size)),
        "column": column,
        "tabName": "fulltext",
        "plate": "",
        "stock": f"{stock_code},{org_id}",
        "searchkey": str(keyword or ""),
        "secid": "",
        "category": str(category or ""),
        "trade": "",
        "seDate": _format_se_date(start_date, end_date),
        "sortName": "",
        "sortType": "",
        "isHLtitle": "true",
    }

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "http://www.cninfo.com.cn/new/disclosure",
        "X-Requested-With": "XMLHttpRequest",
    }

    r0 = sess.post(_CNINFO_HIS_QUERY_URL, data=payload, timeout=timeout_s, headers=headers)
    r0.raise_for_status()
    j0 = r0.json() or {}
    total = int(j0.get("totalAnnouncement") or 0)
    if total <= 0:
        return []

    # CNINFO uses a fixed page size; total pages can be derived from totalAnnouncement.
    total_pages = (total + int(page_size) - 1) // int(page_size)
    if max_pages and max_pages > 0:
        total_pages = min(int(total_pages), int(max_pages))

    out: list[CninfoDisclosureItem] = []
    for page in range(1, int(total_pages) + 1):
        payload["pageNum"] = str(page)
        r = sess.post(_CNINFO_HIS_QUERY_URL, data=payload, timeout=timeout_s, headers=headers)
        r.raise_for_status()
        j = r.json() or {}
        items = j.get("announcements") or []
        for raw in items:
            it = _parse_disclosure_item(raw or {})
            if it:
                out.append(it)

    return out

