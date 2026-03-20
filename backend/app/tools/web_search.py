from tavily import TavilyClient
from app.core.config import settings
from typing import List, Dict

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
        client = _get_client()
        if client is None:
            # Keep the pipeline resilient when running without Tavily configured.
            return []
        response = client.search(
            query=query, 
            search_depth="advanced",
            max_results=max_results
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
