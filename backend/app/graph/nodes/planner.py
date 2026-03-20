from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from app.research.agents import plan_research_task
from app.research.store import get_task_memory
from app.graph.state import AgentState, SubQuery

async def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Manager node: decomposes the query, reflects up to 3 times, and assigns workers.
    """
    original_query = str(state.get("original_query", "") or "").strip()
    task_id = str(state.get("task_id") or "").strip() or None
    memory_summary = str(state.get("task_summary") or "").strip()

    if not memory_summary and task_id and state.get("persist_history"):
        memory = await asyncio.to_thread(get_task_memory, task_id)
        task = memory.get("task") or {}
        memory_summary = str(task.get("summary") or "").strip()
        if not memory_summary:
            recent_msgs = memory.get("messages") or []
            memory_summary = "\n".join(
                f'{m.get("role")}: {str(m.get("content") or "").strip()}'
                for m in recent_msgs[-6:]
                if str(m.get("content") or "").strip()
            )

    plan = await plan_research_task(
        original_query=original_query,
        memory_summary=memory_summary,
        max_reflections=3,
        max_workers=5,
    )

    worker_tasks: List[Dict[str, Any]] = list(plan.get("worker_tasks") or [])
    sub_queries: List[SubQuery] = []
    for idx, task in enumerate(worker_tasks, start=1):
        tools = task.get("tools") or []
        first_tool = str(tools[0]).strip().lower() if tools else "vector"
        sub_queries.append(
            SubQuery(
                query=str(task.get("sub_query") or original_query).strip(),
                tool_name=first_tool,
                worker_name=str(task.get("name") or f"worker-{idx}"),
                allowed_tools=[str(t).strip().lower() for t in tools if str(t).strip()],
                expected_output=str(task.get("expected_output") or "").strip() or None,
                priority=int(task.get("priority") or idx),
            )
        )

    return {
        "manager_plan": plan,
        "sub_queries": sub_queries,
        "worker_tasks": worker_tasks,
        "task_summary": memory_summary or None,
        "current_iteration": int(plan.get("manager_reflection_count") or 0),
    }
