from __future__ import annotations

import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import requests
import yfinance as yf

from app.core.config import settings
from app.ingest.entities.company_registry import CompanyRegistry, load_company_registry_from_json
from app.ingest.entities.extract import extract_entities

_DIRECT_SYMBOL_RE = re.compile(
    r"(?<![A-Z0-9\u4e00-\u9fff])([A-Z]{1,6}(?:-[A-Z]{1,6})?(?:\.[A-Z]{2})?|\d{5,6}(?:\.[A-Z]{2})?)(?![A-Z0-9\u4e00-\u9fff])"
)

_QUERY_TARGETS: list[tuple[tuple[str, ...], dict[str, Any]]] = [
    (("黄金", "金价", "gold"), {"symbol": "GC=F", "asset_type": "commodity", "shortName": "黄金"}),
    (("白银", "银价", "silver"), {"symbol": "SI=F", "asset_type": "commodity", "shortName": "白银"}),
    (("原油", "油价", "crude oil", "oil"), {"symbol": "CL=F", "asset_type": "commodity", "shortName": "原油"}),
    (("天然气", "nat gas", "natural gas"), {"symbol": "NG=F", "asset_type": "commodity", "shortName": "天然气"}),
    (("比特币", "bitcoin", "btc"), {"symbol": "BTC-USD", "asset_type": "crypto", "shortName": "比特币"}),
    (("以太坊", "ethereum", "eth"), {"symbol": "ETH-USD", "asset_type": "crypto", "shortName": "以太坊"}),
    (("标普500", "sp500", "s&p 500", "s&p500"), {"symbol": "^GSPC", "asset_type": "index", "shortName": "标普500"}),
    (("纳斯达克", "nasdaq"), {"symbol": "^IXIC", "asset_type": "index", "shortName": "纳斯达克"}),
    (("美元兑人民币", "usdcny", "usd/cny", "美元人民币"), {"symbol": "USDCNY=X", "asset_type": "fx", "shortName": "美元兑人民币"}),
]
_YFINANCE_COOLDOWN_SECONDS = 600.0
_YFINANCE_SYMBOL_COOLDOWN_UNTIL: dict[str, float] = {}


def _client() -> yf:
    return yf


@lru_cache(maxsize=1)
def _default_company_registry() -> CompanyRegistry:
    repo_root = Path(__file__).resolve().parents[3]
    merged_code_to_name: dict[str, str] = {}
    merged_name_to_code: dict[str, str] = {}

    for fname in ("top50_a_share.json", "top50_tech_a_share.json", "top50_tech_companies.json"):
        path = repo_root / fname
        if not path.exists():
            continue
        try:
            registry = load_company_registry_from_json(path)
        except Exception:
            continue
        merged_code_to_name.update(registry.code_to_name or {})
        merged_name_to_code.update(registry.name_to_code or {})

    return CompanyRegistry(code_to_name=merged_code_to_name, name_to_code=merged_name_to_code)


def _normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).lower()


def _match_keyword_target(query: str) -> dict[str, Any] | None:
    lowered = _normalize_query(query)
    for keywords, target in _QUERY_TARGETS:
        if any(keyword in lowered for keyword in keywords):
            return dict(target)
    return None


def _symbol_candidates_from_code(code: str) -> list[str]:
    raw = str(code or "").strip().upper()
    if not raw:
        return []

    if raw.endswith((".SZ", ".SH", ".SS", ".HK", ".BJ")):
        return [raw]

    if re.fullmatch(r"\d{6}", raw):
        if raw.startswith(("0", "3", "8")):
            return [f"{raw}.SZ"]
        if raw.startswith("6"):
            return [f"{raw}.SH", f"{raw}.SS"]
        if raw.startswith("4"):
            return [f"{raw}.BJ"]
        return [raw]

    if re.fullmatch(r"\d{5}", raw):
        return [f"{raw}.HK"]

    return [raw]


def _match_registry_target(query: str) -> dict[str, Any] | None:
    registry = _default_company_registry()
    lowered = _normalize_query(query)

    for name, code in sorted((registry.name_to_code or {}).items(), key=lambda item: len(item[0]), reverse=True):
        name = str(name or "").strip()
        code = str(code or "").strip()
        if not name or not code:
            continue
        if _normalize_query(name) in lowered:
            candidates = _symbol_candidates_from_code(code)
            if candidates:
                return {
                    "symbol": candidates[0],
                    "candidate_symbols": candidates,
                    "asset_type": "equity",
                    "shortName": name,
                    "source": "registry",
                }

    return None


def _match_direct_symbol(query: str) -> dict[str, Any] | None:
    raw_query = str(query or "").strip()
    q = raw_query.upper()
    if not raw_query:
        return None

    for m in _DIRECT_SYMBOL_RE.finditer(q):
        raw = m.group(1).strip().upper()
        if len(raw) <= 2:
            normalized = _normalize_query(query).upper()
            if normalized not in {raw, f"${raw}"}:
                continue

        is_plain_alpha = bool(re.fullmatch(r"[A-Z]{1,6}", raw))
        explicit_symbol = (
            raw_query.strip().upper() in {raw, f"${raw}"}
            or (m.start() > 0 and q[m.start() - 1] == "$")
            or not is_plain_alpha
        )
        if not explicit_symbol:
            continue

        candidates = _symbol_candidates_from_code(raw)
        if not candidates:
            continue

        asset_type = "equity"
        if raw in {"GC=F", "SI=F", "CL=F", "NG=F"}:
            asset_type = "commodity"
        elif raw.endswith("-USD"):
            asset_type = "crypto"
        elif raw.startswith("^"):
            asset_type = "index"

        return {
            "symbol": candidates[0],
            "candidate_symbols": candidates,
            "asset_type": asset_type,
            "shortName": raw,
            "source": "symbol",
        }
    return None


def _yfinance_on_cooldown(symbol: str) -> bool:
    return _YFINANCE_SYMBOL_COOLDOWN_UNTIL.get(str(symbol or "").upper(), 0.0) > time.monotonic()


def _mark_yfinance_cooldown(symbol: str) -> None:
    normalized = str(symbol or "").strip().upper()
    if normalized:
        _YFINANCE_SYMBOL_COOLDOWN_UNTIL[normalized] = time.monotonic() + _YFINANCE_COOLDOWN_SECONDS


def _resolve_finance_target(query_or_symbol: str) -> dict[str, Any] | None:
    text = str(query_or_symbol or "").strip()
    if not text:
        return None

    for candidate in (
        _match_keyword_target(text),
        _match_registry_target(text),
        _match_direct_symbol(text),
    ):
        if candidate:
            candidate.setdefault("candidate_symbols", [candidate["symbol"]])
            return candidate
    return None


def _to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _to_iso_date(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "date"):
        try:
            return value.date().isoformat()
        except Exception:
            pass
    text = str(value).strip()
    return text or None


def _history_series(history: Any) -> Any:
    if history is None:
        return None
    for column in ("Close", "Adj Close", "close", "adj_close"):
        try:
            if hasattr(history, "__contains__") and column in history:
                series = history[column]
                series = series.dropna()
                if len(series) > 0:
                    return series
        except Exception:
            continue
    try:
        if getattr(history, "shape", (0, 0))[1] > 0:
            series = history.iloc[:, 0].dropna()
            if len(series) > 0:
                return series
    except Exception:
        pass
    return None


def _download_history(symbols: Sequence[str], period: str = "1y") -> tuple[str | None, Any | None]:
    client = _client()
    for symbol in symbols:
        normalized_symbol = str(symbol or "").strip().upper()
        if _yfinance_on_cooldown(normalized_symbol):
            continue
        try:
            history = client.download(
                symbol,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=int(settings.FIN_API_HISTORY_TIMEOUT_SECONDS or 30),
            )
        except Exception as exc:
            lowered = str(exc or "").lower()
            if any(token in lowered for token in ("rate limit", "too many requests", "timed out", "connection", "recv failure")):
                _mark_yfinance_cooldown(normalized_symbol)
            continue

        if history is not None and getattr(history, "empty", True) is False:
            return symbol, history
    return None, None


def _build_history_snapshot(target: dict[str, Any], history: Any, *, symbol: str) -> dict[str, Any]:
    series = _history_series(history)
    if series is None or len(series) == 0:
        return {}

    first_value = _to_float(series.iloc[0])
    last_value = _to_float(series.iloc[-1])
    min_value = _to_float(series.min())
    max_value = _to_float(series.max())
    pct_change = None
    if first_value not in (None, 0):
        pct_change = ((last_value - first_value) / first_value) * 100 if last_value is not None else None

    first_index = _to_iso_date(series.index[0])
    last_index = _to_iso_date(series.index[-1])
    display_name = str(target.get("shortName") or symbol).strip() or symbol
    asset_type = str(target.get("asset_type") or "equity").strip()
    trend_summary = (
        f"{display_name} ({symbol}) 过去 1 年收盘价从 {first_value:.2f} 变动到 {last_value:.2f}，"
        f"区间最高 {max_value:.2f}、最低 {min_value:.2f}，累计涨跌 {pct_change:+.2f}%."
        if None not in (first_value, last_value, min_value, max_value, pct_change)
        else f"{display_name} ({symbol}) 过去 1 年价格数据已获取。"
    )

    return {
        "symbol": symbol,
        "resolved_symbol": symbol,
        "asset_type": asset_type,
        "shortName": display_name,
        "currentPrice": last_value,
        "marketCap": None,
        "peRatio": None,
        "forwardPE": None,
        "dividendYield": None,
        "52WeekHigh": max_value,
        "52WeekLow": min_value,
        "periodStart": first_index,
        "periodEnd": last_index,
        "trend_summary": trend_summary,
        "summary": trend_summary if asset_type != "equity" else "",
    }


def _merge_non_empty(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base or {})
    for key, value in (extra or {}).items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if merged.get(key) in (None, "", [], {}):
            merged[key] = value
    return merged


def get_stock_info(ticker_symbol: str) -> Dict[str, Any]:
    """
    Fetch a lightweight company snapshot without calling `Ticker.info`.
    """
    target = {
        "symbol": str(ticker_symbol or "").strip(),
        "asset_type": "equity",
        "shortName": str(ticker_symbol or "").strip(),
    }
    symbol, history = _download_history(_symbol_candidates_from_code(ticker_symbol), period="1y")
    if history is not None and symbol:
        snapshot = _build_history_snapshot(target, history, symbol=symbol)
    else:
        snapshot = {}

    candidate_symbols = _symbol_candidates_from_code(ticker_symbol)
    if not snapshot and candidate_symbols and not any(_yfinance_on_cooldown(symbol) for symbol in candidate_symbols):
        try:
            ticker = _client().Ticker(candidate_symbols[0])
            fast_info = getattr(ticker, "fast_info", {}) or {}
            current_price = fast_info.get("lastPrice") or fast_info.get("last_price")
            market_cap = fast_info.get("marketCap") or fast_info.get("market_cap")
            snapshot = {
                "symbol": candidate_symbols[0],
                "resolved_symbol": candidate_symbols[0],
                "asset_type": "equity",
                "shortName": str(ticker_symbol or "").strip(),
                "currentPrice": _to_float(current_price),
                "marketCap": _to_float(market_cap),
                "summary": "",
            }
        except Exception as exc:
            lowered = str(exc or "").lower()
            if any(token in lowered for token in ("rate limit", "too many requests", "timed out", "connection", "recv failure")):
                _mark_yfinance_cooldown(candidate_symbols[0])
            snapshot = {}
    return snapshot


def get_alpha_vantage_info(ticker_symbol: str) -> Dict[str, Any]:
    """
    Fetch company overview from Alpha Vantage as a fallback.
    """
    api_key = (settings.ALPHA_VANTAGE_API_KEY or "").strip()
    if not api_key:
        return {}

    try:
        url = (
            "https://www.alphavantage.co/query"
            f"?function=OVERVIEW&symbol={ticker_symbol}&apikey={api_key}"
        )
        response = requests.get(url, timeout=int(settings.FIN_API_HTTP_TIMEOUT_SECONDS or 30))
        data = response.json()

        if not data or "Symbol" not in data:
            return {}

        return {
            "symbol": data.get("Symbol"),
            "resolved_symbol": data.get("Symbol"),
            "asset_type": "equity",
            "shortName": data.get("Name"),
            "currentPrice": None,
            "marketCap": data.get("MarketCapitalization"),
            "peRatio": data.get("PERatio"),
            "forwardPE": data.get("ForwardPE"),
            "dividendYield": data.get("DividendYield"),
            "52WeekHigh": data.get("52WeekHigh"),
            "52WeekLow": data.get("52WeekLow"),
            "summary": data.get("Description"),
        }
    except Exception:
        return {}


def get_combined_fin_info(query_or_symbol: str) -> Dict[str, Any]:
    """
    Resolve a natural-language finance query or explicit symbol into a compact data snapshot.
    """
    target = _resolve_finance_target(query_or_symbol)
    if not target:
        return {}

    symbol = str(target.get("symbol") or "").strip()
    candidates = list(target.get("candidate_symbols") or [symbol])

    # Commodity / index / crypto / FX queries are better served by price history
    # than by company overviews.
    if target.get("asset_type") in {"commodity", "crypto", "index", "fx"}:
        resolved_symbol, history = _download_history(candidates, period="1y")
        if resolved_symbol and history is not None:
            return _build_history_snapshot(target, history, symbol=resolved_symbol)
        return {}

    info = get_stock_info(symbol or str(query_or_symbol or "").strip())
    if info:
        info = _merge_non_empty(info, _build_history_snapshot(target, _download_history([info.get("symbol") or symbol])[1], symbol=str(info.get("symbol") or symbol)))
        if info.get("summary"):
            return info

    av_info = get_alpha_vantage_info(symbol or str(query_or_symbol or "").strip())
    if av_info:
        if info:
            return _merge_non_empty(info, av_info)
        return av_info

    return info or {}


def format_fin_results(data: Dict[str, Any], symbol: str) -> str:
    """
    Format financial data into a readable string context.
    """
    if not data:
        return f"Could not retrieve financial data for {symbol}."

    display_name = data.get("shortName", symbol)
    context = f"Financial Data for {display_name} ({data.get('resolved_symbol', symbol)}):\n"
    context += f"- Current Price: {data.get('currentPrice')}\n"
    context += f"- Market Cap: {data.get('marketCap')}\n"
    context += f"- P/E Ratio (Trailing): {data.get('peRatio')}\n"
    context += f"- Forward P/E: {data.get('forwardPE')}\n"
    if data.get("trend_summary"):
        context += f"- Trend Summary: {data.get('trend_summary')}\n"
    if data.get("summary"):
        context += f"\nSummary: {str(data.get('summary'))[:500]}..."

    return context
