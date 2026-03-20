from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any, Dict, Iterable, List

from app.graph.state import AgentState, RetrievedContext, SubQuery
from app.research.agents import run_worker_task
from app.tools.fin_api import format_fin_results, get_combined_fin_info
from app.tools.graph_neo4j import search_graph
from app.tools.vector_qdrant import search_vector
from app.tools.web_search import format_tavily_results, search_web
from app.utils.reranker import rerank_contexts


def _legacy_retrieval_contexts(sub_queries: Iterable[SubQuery], original_query: str) -> List[RetrievedContext]:
    gathered_contexts: List[RetrievedContext] = []
    requested_tools = {getattr(sq, "tool_name", "").lower() for sq in (sub_queries or [])}

    for sq in sub_queries:
        tool_name = sq.tool_name.lower()

        if tool_name == "web":
            results = search_web(sq.query)
            formatted = format_tavily_results(results)
            for item in formatted:
                gathered_contexts.append(
                    RetrievedContext(
                        content=item["content"],
                        source=f"web:{item['source']}" if item.get("source") else "web:",
                        score=item["score"],
                        published_at=item.get("published_at"),
                    )
                )

        elif tool_name == "fin_api":
            try:
                parts = sq.query.split()
                ticker = parts[-1].strip("()[],.") if parts else "AAPL"
                data = get_combined_fin_info(ticker)
                content = format_fin_results(data, ticker)
                gathered_contexts.append(
                    RetrievedContext(
                        content=content,
                        source=f"fin_api:{ticker}",
                        score=0.9,
                        published_at=dt.date.today().isoformat(),
                    )
                )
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
                            published_at=item.get("published_at"),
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
                            published_at=item.get("published_at"),
                        )
                    )
            except Exception as e:
                print(f"Error in graph tool for query '{sq.query}': {e}")

        else:
            gathered_contexts.append(
                RetrievedContext(
                    content=f"MOCK CONTENT: Information retrieved for query '{sq.query}' using tool '{sq.tool_name}'.",
                    source=f"mock_source_{tool_name}",
                    score=0.5,
                    published_at=None,
                )
            )

    if "vector" not in requested_tools:
        try:
            results = search_vector(original_query, max_results=3)
            for item in results:
                gathered_contexts.append(
                    RetrievedContext(
                        content=item["content"],
                        source=item["source"],
                        score=item["score"],
                        published_at=item.get("published_at"),
                    )
                )
        except Exception as e:
            print(f"Error in auto vector fallback for query '{original_query}': {e}")

    return rerank_contexts(gathered_contexts, original_query)


def _normalize_worker_tasks(state: AgentState) -> List[Dict[str, Any]]:
    worker_tasks = list(state.get("worker_tasks") or [])
    if worker_tasks:
        return worker_tasks

    legacy_tasks: List[Dict[str, Any]] = []
    for idx, sq in enumerate(state.get("sub_queries") or [], start=1):
        tools = list(getattr(sq, "allowed_tools", None) or [getattr(sq, "tool_name", "vector")])
        legacy_tasks.append(
            {
                "name": getattr(sq, "worker_name", None) or f"worker-{idx}",
                "sub_query": sq.query,
                "tools": tools,
                "expected_output": getattr(sq, "expected_output", None),
                "priority": getattr(sq, "priority", idx),
            }
        )
    return legacy_tasks


async def retriever_node(state: AgentState) -> Dict[str, Any]:
    """
    Worker dispatcher node.

    If the manager has produced worker tasks, run them in parallel with reflection
    and compaction. Otherwise fall back to the legacy direct retriever behavior
    for compatibility with older tests and routes.
    """
    worker_tasks = _normalize_worker_tasks(state)
    original_query = str(state.get("original_query", "") or "").strip()

    if not state.get("manager_plan") and not state.get("worker_tasks"):
        gathered_contexts = _legacy_retrieval_contexts(state.get("sub_queries", []), original_query)
        return {"gathered_contexts": gathered_contexts}

    task_id = str(state.get("task_id") or "").strip() or original_query or "task"
    memory_summary = str(state.get("task_summary") or "").strip()

    async def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
        return await run_worker_task(
            task_id=task_id,
            worker_name=str(task.get("name") or "worker"),
            sub_query=str(task.get("sub_query") or original_query),
            allowed_tools=task.get("tools") or ["vector"],
            memory_summary=memory_summary,
        )

    worker_results = await asyncio.gather(*[_run_one(task) for task in worker_tasks])

    gathered_contexts: List[RetrievedContext] = []
    for result in worker_results:
        for item in result.get("raw_evidence", []) or []:
            content = str(item.get("content") or "").strip()
            source = str(item.get("source") or "").strip()
            if not content or not source:
                continue
            gathered_contexts.append(
                RetrievedContext(
                    content=content,
                    source=source,
                    score=float(item.get("score") or 0.0),
                    published_at=item.get("published_at"),
                )
            )

    final_contexts = rerank_contexts(gathered_contexts, original_query)

    return {
        "worker_results": worker_results,
        "gathered_contexts": final_contexts,
        "sub_queries": state.get("sub_queries", []),
    }
