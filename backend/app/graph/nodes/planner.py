from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from app.research.agents import plan_research_task
from app.research.memory import load_manager_memory_bundle
from app.graph.state import AgentState, SubQuery

async def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    Manager node: decomposes the query, reflects up to 3 times, and assigns workers.
    """
    original_query = str(state.get("original_query", "") or "").strip()
    task_id = str(state.get("task_id") or "").strip() or None
    memory_summary = str(state.get("task_summary") or "").strip()
    memory_bundle: Dict[str, Any] = {}

    if task_id and state.get("persist_history"):
        memory_bundle = await asyncio.to_thread(
            load_manager_memory_bundle,
            task_id=task_id,
            query=original_query,
            include_episodic=False,
            include_semantic=False,
        )
        memory_summary = str(memory_bundle.get("summary") or memory_summary).strip()

    plan = await plan_research_task(
        original_query=original_query,
        memory_summary=memory_summary if memory_summary else (json.dumps(memory_bundle, ensure_ascii=False) if memory_bundle else ""),
        max_reflections=3,
        max_workers=5,
    )

    worker_tasks: List[Dict[str, Any]] = list(plan.get("worker_tasks") or [])
    sub_queries: List[SubQuery] = []
    for idx, task in enumerate(worker_tasks, start=1):
        tools = task.get("allowed_tools") or task.get("tools") or []
        first_tool = str(tools[0]).strip().lower() if tools else "vector"
        sub_queries.append(
            SubQuery(
                query=str(task.get("sub_query") or original_query).strip(),
                tool_name=first_tool,
                worker_name=str(task.get("worker_name") or task.get("name") or f"worker-{idx}"),
                allowed_tools=[str(t).strip().lower() for t in tools if str(t).strip()],
                expected_output=str(task.get("expected_output") or "").strip() or None,
                priority=int(task.get("priority") or idx),
                done_condition=str(task.get("done_condition") or "").strip() or None,
                constraints=[str(item).strip() for item in (task.get("constraints") or []) if str(item).strip()],
            )
        )

    return {
        "manager_plan": plan,
        "sub_queries": sub_queries,
        "worker_tasks": worker_tasks,
        "task_summary": memory_summary or None,
        "working_memory": memory_bundle.get("working_memory") or {},
        "task_memory": memory_bundle.get("task_memory") or {},
        "memory_bundle": memory_bundle,
        "current_iteration": int(plan.get("manager_reflection_count") or 0),
    }
