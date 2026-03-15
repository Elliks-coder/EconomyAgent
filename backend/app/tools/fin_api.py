import yfinance as yf
import requests
from typing import Dict, Any
from app.core.config import settings

def get_stock_info(ticker_symbol: str) -> Dict[str, Any]:
    """
    Fetch comprehensive stock information using yfinance.
    """
    try:
        ticker = yf.Ticker(ticker_symbol)
        info = ticker.info
        
        # Extract key financial metrics
        key_data = {
            "symbol": info.get("symbol"),
            "shortName": info.get("shortName"),
            "currentPrice": info.get("currentPrice"),
            "marketCap": info.get("marketCap"),
            "peRatio": info.get("trailingPE"),
            "forwardPE": info.get("forwardPE"),
            "dividendYield": info.get("dividendYield"),
            "52WeekHigh": info.get("fiftyTwoWeekHigh"),
            "52WeekLow": info.get("fiftyTwoWeekLow"),
            "summary": info.get("longBusinessSummary")
        }
        return key_data
    except Exception as e:
        print(f"Error fetching financial data for '{ticker_symbol}': {e}")
        return {}

def get_alpha_vantage_info(ticker_symbol: str) -> Dict[str, Any]:
    """
    Fetch company overview from Alpha Vantage as a fallback.
    """
    try:
        url = f"https://www.alphavantage.co/query?function=OVERVIEW&symbol={ticker_symbol}&apikey={settings.ALPHA_VANTAGE_API_KEY}"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if not data or "Symbol" not in data:
            return {}
            
        key_data = {
            "symbol": data.get("Symbol"),
            "shortName": data.get("Name"),
            "currentPrice": "N/A (Use yfinance or web search)", # Alpha Vantage overview doesn't have real-time price
            "marketCap": data.get("MarketCapitalization"),
            "peRatio": data.get("PERatio"),
            "forwardPE": data.get("ForwardPE"),
            "dividendYield": data.get("DividendYield"),
            "52WeekHigh": data.get("52WeekHigh"),
            "52WeekLow": data.get("52WeekLow"),
            "summary": data.get("Description")
        }
        return key_data
    except Exception as e:
        print(f"Error fetching Alpha Vantage data for '{ticker_symbol}': {e}")
        return {}

def get_combined_fin_info(ticker_symbol: str) -> Dict[str, Any]:
    """
    Tries yfinance first, falls back to Alpha Vantage if it fails or returns empty summary.
    """
    info = get_stock_info(ticker_symbol)
    
    # If yfinance failed or didn't return a meaningful summary, try Alpha Vantage
    if not info or not info.get("summary"):
        print(f"yfinance failed or returned incomplete data for {ticker_symbol}, trying Alpha Vantage...")
        av_info = get_alpha_vantage_info(ticker_symbol)
        if av_info:
            return av_info
            
    return info

def format_fin_results(data: Dict[str, Any], symbol: str) -> str:
    """
    Format financial data into a readable string context.
    """
    if not data:
        return f"Could not retrieve financial data for {symbol}."
        
    context = f"Financial Data for {data.get('shortName', symbol)} ({symbol}):\n"
    context += f"- Current Price: {data.get('currentPrice')}\n"
    context += f"- Market Cap: {data.get('marketCap')}\n"
    context += f"- P/E Ratio (Trailing): {data.get('peRatio')}\n"
    context += f"- Forward P/E: {data.get('forwardPE')}\n"
    if data.get("summary"):
        context += f"\nCompany Summary: {data.get('summary')[:500]}..."
        
    return context
