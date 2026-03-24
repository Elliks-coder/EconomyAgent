from __future__ import annotations

import asyncio
from typing import Any, Dict, Iterable, List

from app.core.config import settings
from app.graph.state import AgentState, RetrievedContext, SubQuery
from app.research.agents import _tool_timeout_seconds, execute_tool, run_worker_task
from app.utils.reranker import rerank_contexts


async def _legacy_retrieval_contexts(sub_queries: Iterable[SubQuery], original_query: str) -> List[RetrievedContext]:
    sub_query_list = list(sub_queries or [])
    requested_tools = {getattr(sq, "tool_name", "").lower() for sq in sub_query_list}

    async def _run_one(sq: SubQuery) -> list[RetrievedContext]:
        tool_name = sq.tool_name.lower()

        if tool_name in {"web", "vector", "graph", "fin_api"}:
            try:
                results = await asyncio.wait_for(
                    execute_tool(tool_name, sq.query, limit=5 if tool_name == "graph" else 3),
                    timeout=_tool_timeout_seconds(tool_name),
                )
            except asyncio.TimeoutError:
                print(
                    f"Tool '{tool_name}' timed out after {_tool_timeout_seconds(tool_name):.1f}s for query '{sq.query}'"
                )
                return []
            except Exception as e:
                print(f"Error in {tool_name} tool for query '{sq.query}': {e}")
                return []

            contexts: list[RetrievedContext] = []
            for item in results:
                content = str(item.get("content") or "").strip()
                source = str(item.get("source") or "").strip()
                if not content or not source:
                    continue
                if tool_name == "web" and not source.startswith("web:"):
                    source = f"web:{source}"
                elif tool_name == "graph" and not source.startswith("graph:"):
                    source = f"graph:{source}"
                contexts.append(
                    RetrievedContext(
                        content=content,
                        source=source,
                        score=float(item.get("score") or 0.0),
                        published_at=item.get("published_at"),
                    )
                )
            return contexts

        return [
            RetrievedContext(
                content=f"MOCK CONTENT: Information retrieved for query '{sq.query}' using tool '{sq.tool_name}'.",
                source=f"mock_source_{tool_name}",
                score=0.5,
                published_at=None,
            )
        ]

    gathered_batches = await asyncio.gather(*[_run_one(sq) for sq in sub_query_list], return_exceptions=True)
    gathered_contexts: List[RetrievedContext] = []
    for batch in gathered_batches:
        if isinstance(batch, Exception):
            continue
        gathered_contexts.extend(batch)

    if "vector" not in requested_tools:
        try:
            results = await asyncio.wait_for(
                execute_tool("vector", original_query, limit=3),
                timeout=_tool_timeout_seconds("vector"),
            )
        except asyncio.TimeoutError:
            print(f"Tool 'vector' timed out after {_tool_timeout_seconds('vector'):.1f}s for query '{original_query}'")
            results = []
        except Exception as e:
            print(f"Error in auto vector fallback for query '{original_query}': {e}")
            results = []

        for item in results:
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
                "worker_name": getattr(sq, "worker_name", None) or f"worker-{idx}",
                "sub_query": sq.query,
                "allowed_tools": tools,
                "done_condition": getattr(sq, "done_condition", None),
                "constraints": list(getattr(sq, "constraints", None) or []),
            }
        )
    return legacy_tasks


def _worker_timeout_result(task: Dict[str, Any], *, error_message: str) -> Dict[str, Any]:
    worker_name = str(task.get("worker_name") or task.get("name") or "worker")
    sub_query = str(task.get("sub_query") or "").strip()
    allowed_tools = list(task.get("allowed_tools") or task.get("tools") or [])
    reflection = {
        "status": "failed",
        "sufficiency": 0.0,
        "done_condition_met": False,
        "missing_aspects": [error_message],
        "constraint_violations": [],
        "retry_recommended": False,
        "next_tool_order": allowed_tools,
        "next_focus": [],
        "reasoning": error_message,
    }
    return {
        "worker_name": worker_name,
        "sub_query": sub_query,
        "status": "failed",
        "allowed_tools": allowed_tools,
        "raw_evidence": [],
        "reflection": reflection,
        "compact": {
            "summary": error_message,
            "confidence": 0.0,
            "open_questions": [sub_query] if sub_query else [],
            "evidence_ids": [],
            "key_findings": [],
        },
    }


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
        gathered_contexts = await _legacy_retrieval_contexts(state.get("sub_queries", []), original_query)
        return {"gathered_contexts": gathered_contexts}

    task_id = str(state.get("task_id") or "").strip() or original_query or "task"
    memory_summary = str(state.get("task_summary") or "").strip()

    async def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
        worker_timeout = float(settings.WORKER_EXECUTION_TIMEOUT_SECONDS or 180)
        try:
            return await asyncio.wait_for(
                run_worker_task(
                    task_id=task_id,
                    worker_name=str(task.get("worker_name") or task.get("name") or "worker"),
                    sub_query=str(task.get("sub_query") or original_query),
                    allowed_tools=task.get("allowed_tools") or task.get("tools") or ["vector"],
                    done_condition=str(task.get("done_condition") or "").strip(),
                    constraints=list(task.get("constraints") or []),
                    memory_summary=memory_summary,
                ),
                timeout=worker_timeout,
            )
        except asyncio.TimeoutError:
            return _worker_timeout_result(
                task,
                error_message=f"Worker exceeded {worker_timeout:.0f}s and was stopped to keep the overall report responsive.",
            )
        except Exception as exc:
            return _worker_timeout_result(
                task,
                error_message=f"Worker failed before completion: {exc}",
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
