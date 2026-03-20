from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from typing import Any, Callable, Sequence

from app.graph.workflow import app_graph


def _ctx_get(ctx: Any, key: str) -> Any:
    if ctx is None:
        return None
    if hasattr(ctx, key):
        return getattr(ctx, key)
    if isinstance(ctx, dict):
        return ctx.get(key)
    return None


async def run_agent_once(query: str, *, thread_id: str | None = None) -> dict[str, Any]:
    """
    Runs the full LangGraph workflow once and returns a normalized sample dict.
    """
    q = str(query or "").strip()
    if not q:
        raise ValueError("query must be non-empty")

    initial_state = {
        "task_id": config["configurable"]["thread_id"],
        "original_query": q,
        "task_summary": None,
        "persist_history": False,
        "manager_plan": {},
        "sub_queries": [],
        "worker_tasks": [],
        "worker_results": [],
        "gathered_contexts": [],
        "report_draft": None,
        "final_report": None,
        "current_iteration": 0,
        "session_id": None,
        "messages": [],
    }
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}

    t0 = time.perf_counter()
    out_state = await app_graph.ainvoke(initial_state, config=config)
    latency_s = float(time.perf_counter() - t0)

    answer = str((out_state or {}).get("report_draft") or "").strip()
    contexts = (out_state or {}).get("gathered_contexts") or []

    ctx_texts: list[str] = []
    ctx_sources: list[str] = []
    ctx_published_at: list[str | None] = []
    for ctx in contexts:
        content = str(_ctx_get(ctx, "content") or "").strip()
        source = str(_ctx_get(ctx, "source") or "").strip()
        published_at = _ctx_get(ctx, "published_at")
        published_at = str(published_at).strip() if published_at else None
        if content:
            ctx_texts.append(content)
            ctx_sources.append(source)
            ctx_published_at.append(published_at)

    return {
        "id": config["configurable"]["thread_id"],
        "question": q,
        "answer": answer,
        "contexts": ctx_texts,
        "sources": ctx_sources,
        "contexts_published_at": ctx_published_at,
        "latency_s": latency_s,
        "collected_at": dt.datetime.now().isoformat(),
    }


async def collect_samples(
    questions: Sequence[dict[str, Any]],
    *,
    max_items: int = 0,
    concurrency: int = 1,
    runner: Callable[[str], "asyncio.Future"] | None = None,
) -> list[dict[str, Any]]:
    """
    Collects {question, answer, contexts} samples by running the agent.

    The `runner` is injectable for tests.
    """
    items = list(questions or [])
    if max_items and int(max_items) > 0:
        items = items[: int(max_items)]

    sem = asyncio.Semaphore(max(1, int(concurrency or 1)))
    out: list[dict[str, Any]] = []
    run = runner or (lambda q: run_agent_once(q))

    async def _one(it: dict[str, Any]) -> dict[str, Any]:
        q = str(it.get("question") or "").strip()
        qid = str(it.get("id") or "").strip() or None
        async with sem:
            try:
                sample = await run(q)
                if qid:
                    sample["id"] = qid
                if it.get("metadata"):
                    sample["metadata"] = it.get("metadata")
                return sample
            except Exception as e:
                return {
                    "id": qid or str(uuid.uuid4()),
                    "question": q,
                    "answer": "",
                    "contexts": [],
                    "sources": [],
                    "contexts_published_at": [],
                    "latency_s": 0.0,
                    "collected_at": dt.datetime.now().isoformat(),
                    "error": str(e),
                }

    tasks = [_one(it) for it in items if str(it.get("question") or "").strip()]
    for coro in asyncio.as_completed(tasks):
        out.append(await coro)
    return out
