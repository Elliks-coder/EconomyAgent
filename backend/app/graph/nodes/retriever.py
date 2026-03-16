from typing import Dict, Any

from app.graph.state import AgentState, RetrievedContext
from app.tools.web_search import search_web, format_tavily_results
from app.tools.fin_api import get_combined_fin_info, format_fin_results
from app.tools.vector_qdrant import search_vector
from app.tools.graph_neo4j import search_graph
from app.utils.reranker import rerank_contexts

async def retriever_node(state: AgentState) -> Dict[str, Any]:
    """
    Retriever node that dispatches sub-queries to appropriate tools.
    """
    sub_queries = state.get("sub_queries", [])
    gathered_contexts = []
    requested_tools = {getattr(sq, "tool_name", "").lower() for sq in (sub_queries or [])}
    
    for sq in sub_queries:
        tool_name = sq.tool_name.lower()
        
        if tool_name == "web":
            # Call Tavily
            results = search_web(sq.query)
            formatted = format_tavily_results(results)
            for item in formatted:
                ctx = RetrievedContext(
                    content=item["content"],
                    source=f"web:{item['source']}" if item.get("source") else "web:",
                    score=item["score"]
                )
                gathered_contexts.append(ctx)
                
        elif tool_name == "fin_api":
            # Simple heuristic to extract a symbol (e.g. AAPL) from query
            # For a real app, the Planner would output the exact ticker symbol.
            # Here, we assume the query contains the symbol or we just search the web as fallback
            # We'll mock a simple extraction or default to a generic search for now.
            try:
                # We expect the planner to provide the ticker if it recommends fin_api
                parts = sq.query.split()
                # Dummy logic: take the last word as a ticker if applicable, otherwise fallback
                ticker = parts[-1].strip("()[],.") if parts else "AAPL"
                data = get_combined_fin_info(ticker)
                content = format_fin_results(data, ticker)
                ctx = RetrievedContext(
                    content=content,
                    source=f"fin_api:{ticker}",
                    score=0.9  # High confidence for direct API hits
                )
                gathered_contexts.append(ctx)
            except Exception as e:
                print(f"Error in fin_api tool for query '{sq.query}': {e}")

        elif tool_name == "vector":
            try:
                results = search_vector(sq.query, max_results=3)
                for item in results:
                    gathered_contexts.append(
                        RetrievedContext(
                            content=item["content"],
                            source=item["source"],
                            score=item["score"],
                        )
                    )
            except Exception as e:
                print(f"Error in vector tool for query '{sq.query}': {e}")

        elif tool_name == "graph":
            try:
                results = search_graph(sq.query, max_results=5)
                for item in results:
                    gathered_contexts.append(
                        RetrievedContext(
                            content=item["content"],
                            source=f"graph:{item['source']}" if item.get("source") else "graph:",
                            score=item["score"],
                        )
                    )
            except Exception as e:
                print(f"Error in graph tool for query '{sq.query}': {e}")
                
        else:
            # Unknown tool fallback (keeps the pipeline resilient).
            ctx = RetrievedContext(
                content=f"MOCK CONTENT: Information retrieved for query '{sq.query}' using tool '{sq.tool_name}'.",
                source=f"mock_source_{tool_name}",
                score=0.5
            )
            gathered_contexts.append(ctx)

    # Safety net: ensure we always try the internal knowledge base at least once.
    # This makes the system resilient when the Planner over-selects `web`.
    if "vector" not in requested_tools:
        try:
            results = search_vector(state.get("original_query", ""), max_results=3)
            for item in results:
                gathered_contexts.append(
                    RetrievedContext(
                        content=item["content"],
                        source=item["source"],
                        score=item["score"],
                    )
                )
        except Exception as e:
            print(f"Error in auto vector fallback for query '{state.get('original_query','')}': {e}")
             
    # Rerank contexts
    final_contexts = rerank_contexts(gathered_contexts, state.get("original_query", ""))
        
    return {"gathered_contexts": final_contexts}
