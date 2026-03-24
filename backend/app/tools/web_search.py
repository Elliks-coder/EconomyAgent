from typing import Dict, List

from tavily import TavilyClient

from app.core.config import settings
from app.tools.query_utils import DEFAULT_WEB_QUERY_MAX_CHARS, compact_search_query

def _get_client() -> TavilyClient | None:
    api_key = (settings.TAVILY_API_KEY or "").strip()
    if not api_key:
        return None
    return TavilyClient(api_key=api_key)

def search_web(query: str, max_results: int = 3) -> List[Dict]:
    """
    Search the web using Tavily.
    """
    try:
        compact_query = compact_search_query(
            query,
            max_chars=int(DEFAULT_WEB_QUERY_MAX_CHARS),
            max_focus_items=3,
            focus_item_max_chars=72,
        )
        if not compact_query:
            return []
        client = _get_client()
        if client is None:
            # Keep the pipeline resilient when running without Tavily configured.
            return []
        response = client.search(
            query=compact_query,
            search_depth="fast",
            max_results=max_results,
            timeout=int(settings.WEB_SEARCH_TIMEOUT_SECONDS or 30),
            include_answer=False,
            include_raw_content=False,
        )
        return response.get("results", [])
    except Exception as e:
        print(f"Error searching web for '{query}': {e}")
        return []

def format_tavily_results(results: List[Dict]) -> List[Dict]:
    """
    Format Tavily results to a standard structure.
    """
    formatted = []
    for r in results:
        formatted.append({
            "content": r.get("content", ""),
            "source": r.get("url", ""),
            "score": r.get("score", 0.0),
            # Best-effort passthrough when the provider returns a date field.
            "published_at": r.get("published_date") or r.get("published_at") or r.get("date"),
        })
    return formatted
