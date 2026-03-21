from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Iterable

from app.graph.workflow import app_graph
from app.research.artifacts import write_markdown_artifact
from app.research.store import (
    append_event,
    append_message,
    append_worker_run,
    create_session,
    finish_session,
    get_task_detail,
    get_task_memory,
    list_events,
    list_tasks,
    upsert_task_memory_state,
    upsert_working_memory_snapshot,
    upsert_task,
)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _build_worker_worklog_markdown(worker_result: Dict[str, Any]) -> str:
    compact = worker_result.get("compact") or {}
    reflection = worker_result.get("reflection") or {}
    evidence = worker_result.get("raw_evidence") or []
    lines = [
        f"# Worker Worklog: {worker_result.get('worker_name') or 'worker'}",
        "",
        f"- Sub-question: {worker_result.get('sub_query') or ''}",
        f"- Status: {worker_result.get('status') or 'completed'}",
        f"- Allowed tools: {', '.join(worker_result.get('allowed_tools') or [])}",
        "",
        "## Reflection",
        json.dumps(reflection, ensure_ascii=False, indent=2, default=str),
        "",
        "## Evidence",
    ]
    for item in evidence:
        lines.append(
            f"- {item.get('source') or 'source'} | score={item.get('score') or 0} | "
            f"{str(item.get('content') or '').strip()}"
        )
    lines.extend(
        [
            "",
            "## Compact",
            json.dumps(compact, ensure_ascii=False, indent=2, default=str),
        ]
    )
    return "\n".join(lines).strip() + "\n"


async def run_research_task(
    *,
    task_id: str,
    query: str,
    persist_history: bool = True,
) -> dict[str, Any]:
    memory = get_task_memory(task_id)
    task = memory.get("task") or {}
    summary = str(task.get("summary") or "").strip()
    if not summary:
        recent_messages = memory.get("messages") or []
        summary = "\n".join(
            f'{m.get("role")}: {str(m.get("content") or "").strip()}'
            for m in recent_messages[-6:]
            if str(m.get("content") or "").strip()
        )

    session_id = create_session(
        task_id=task_id,
        title=str(task.get("title") or query[:80]).strip() or query[:80],
        root_query=query,
        summary_snapshot=summary or None,
        status="running",
    )
    append_message(
        task_id=task_id,
        session_id=session_id,
        role="user",
        content=query,
    )
    upsert_working_memory_snapshot(
        task_id=task_id,
        session_id=session_id,
        snapshot={
            "current_goal": query,
            "constraints": [],
            "current_plan": {},
            "recent_errors": [],
            "recent_turns": [{"role": "user", "content": query}],
            "last_manager_compact": {},
        },
    )
    upsert_task_memory_state(
        task_id=task_id,
        session_id=session_id,
        state={
            "global_goal": query,
            "global_plan": [],
            "current_progress": ["task_started"],
            "known_facts": [],
            "open_questions": [],
            "last_report_markdown": "",
            "last_worker_artifacts": [],
        },
    )

    initial_state = {
        "task_id": task_id,
        "original_query": query,
        "task_summary": summary or None,
        "persist_history": bool(persist_history),
        "manager_plan": {},
        "sub_queries": [],
        "worker_tasks": [],
        "worker_results": [],
        "gathered_contexts": [],
        "report_draft": None,
        "final_report": None,
        "current_iteration": 0,
        "session_id": session_id,
        "messages": [],
    }
    config = {"configurable": {"thread_id": task_id}}

    final_state: dict[str, Any] = initial_state
    try:
        async for event in app_graph.astream(initial_state, config=config):
            final_state = {**final_state, **event}
            if "planner" in event:
                payload = _jsonable(event["planner"])
                append_event(
                    task_id=task_id,
                    session_id=session_id,
                    event_type="manager_plan",
                    payload=payload,
                )
            elif "retriever" in event:
                payload = _jsonable(event["retriever"])
                worker_results = payload.get("worker_results") or []
                for worker_result in worker_results:
                    worker_run_id = append_worker_run(
                        task_id=task_id,
                        session_id=session_id,
                        worker_name=str(worker_result.get("worker_name") or "worker"),
                        sub_query=str(worker_result.get("sub_query") or query),
                        tools=list(worker_result.get("allowed_tools") or []),
                        reflection=_jsonable(worker_result.get("reflection") or {}),
                        compact=_jsonable(worker_result.get("compact") or {}),
                        status=str(worker_result.get("status") or "completed"),
                        confidence=float((worker_result.get("compact") or {}).get("confidence") or 0.0),
                    )
                    write_markdown_artifact(
                        task_id=task_id,
                        session_id=session_id,
                        worker_run_id=worker_run_id,
                        artifact_type="worker_worklog_md",
                        title=str(worker_result.get("worker_name") or "worker"),
                        markdown_content=_build_worker_worklog_markdown(worker_result),
                        json_content=_jsonable(worker_result),
                        evidence_refs=list((worker_result.get("compact") or {}).get("evidence_ids") or []),
                    )
                append_event(
                    task_id=task_id,
                    session_id=session_id,
                    event_type="worker_results",
                    payload=payload,
                )
            elif "writer" in event:
                payload = _jsonable(event["writer"])
                report = str(payload.get("report_draft") or payload.get("final_report") or "").strip()
                append_event(
                    task_id=task_id,
                    session_id=session_id,
                    event_type="final_report",
                    payload=payload,
                )
                if report:
                    retriever_payload = final_state.get("retriever") or {}
                    worker_results = retriever_payload.get("worker_results") or []
                    write_markdown_artifact(
                        task_id=task_id,
                        session_id=session_id,
                        artifact_type="final_report_md",
                        title=str(task.get("title") or query[:80]).strip() or query[:80],
                        markdown_content=report,
                        json_content=payload,
                        evidence_refs=list(
                            {
                                str(src)
                                for worker_result in worker_results
                                for src in ((worker_result.get("compact") or {}).get("evidence_ids") or [])
                            }
                        ),
                    )
                append_message(
                    task_id=task_id,
                    session_id=session_id,
                    role="assistant",
                    content=report,
                )
                upsert_task(
                    task_id=task_id,
                    title=str(task.get("title") or query[:80]).strip() or query[:80],
                    root_query=query,
                    status="completed",
                    summary=report[:1200] if report else summary or None,
                    final_report=report or None,
                    last_session_id=session_id,
                )
                upsert_working_memory_snapshot(
                    task_id=task_id,
                    session_id=session_id,
                    snapshot={
                        "current_goal": query,
                        "constraints": [],
                        "current_plan": _jsonable(payload.get("manager_plan") or {}),
                        "recent_errors": [],
                        "recent_turns": [
                            {"role": "user", "content": query},
                            {"role": "assistant", "content": report},
                        ],
                        "last_manager_compact": _jsonable(payload.get("manager_plan") or {}),
                    },
                )
                upsert_task_memory_state(
                    task_id=task_id,
                    session_id=session_id,
                    state={
                        "global_goal": query,
                        "global_plan": _jsonable((payload.get("manager_plan") or {}).get("worker_tasks") or []),
                        "current_progress": ["final_report_written"],
                        "known_facts": [],
                        "open_questions": [],
                        "last_report_markdown": report or "",
                        "last_worker_artifacts": [
                            {
                                "worker_name": str(worker_result.get("worker_name") or "worker"),
                                "status": str(worker_result.get("status") or "completed"),
                            }
                            for worker_result in worker_results
                        ],
                    },
                )
                final_state["report_draft"] = payload.get("report_draft")
                final_state["final_report"] = report
                finish_session(session_id, status="completed", summary_snapshot=report[:1200] if report else None)
        return final_state
    except Exception as exc:
        append_event(
            task_id=task_id,
            session_id=session_id,
            event_type="error",
            payload={"error": str(exc)},
        )
        upsert_task(
            task_id=task_id,
            title=str(task.get("title") or query[:80]).strip() or query[:80],
            root_query=query,
            status="failed",
            last_session_id=session_id,
        )
        finish_session(session_id, status="failed")
        raise


def get_history_tasks(limit: int = 20, offset: int = 0):
    return list_tasks(limit=limit, offset=offset)


def get_history_task(task_id: str):
    return get_task_detail(task_id)


def get_task_event_stream(task_id: str, *, after_seq: int = 0):
    return list_events(task_id, after_seq=after_seq)
