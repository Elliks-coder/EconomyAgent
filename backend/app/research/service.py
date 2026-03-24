from __future__ import annotations

import asyncio
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, Iterable

from app.core.langsmith import langsmith_traceable, langsmith_tracing_context
from app.graph.workflow import app_graph
from app.research.artifacts import register_file_artifact, write_markdown_artifact
from app.research import memory as research_memory
from app.research.store import (
    append_event,
    append_message,
    append_worker_run,
    create_session,
    finish_session,
    get_artifact,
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


def _artifact_url(artifact_id: str) -> str:
    return f"/api/v1/research/artifact/{artifact_id}/file"


def _normalize_attachment_payload(artifact: Dict[str, Any]) -> Dict[str, Any]:
    json_content = artifact.get("json_content") if isinstance(artifact.get("json_content"), dict) else {}
    artifact_path = Path(str(artifact.get("artifact_path") or ""))
    media_type = str(json_content.get("media_type") or mimetypes.guess_type(artifact_path.name)[0] or "application/octet-stream")
    artifact_kind = str(json_content.get("artifact_kind") or ("chart" if media_type.startswith("image/") else "file"))
    return {
        "artifact_id": str(artifact.get("artifact_id") or ""),
        "artifact_type": str(artifact.get("artifact_type") or ""),
        "title": str(artifact.get("title") or artifact_path.name or "artifact"),
        "url": _artifact_url(str(artifact.get("artifact_id") or "")),
        "media_type": media_type,
        "artifact_kind": artifact_kind,
        "file_name": str(json_content.get("file_name") or artifact_path.name),
        "previewable": media_type.startswith("image/"),
        "worker_name": str(json_content.get("worker_name") or ""),
        "source_id": str(json_content.get("source_id") or ""),
    }


def _persist_worker_file_artifacts(
    *,
    task_id: str,
    session_id: str,
    worker_run_id: str,
    worker_result: Dict[str, Any],
) -> list[Dict[str, Any]]:
    attachments: list[Dict[str, Any]] = []
    worker_name = str(worker_result.get("worker_name") or "worker")
    for evidence in worker_result.get("raw_evidence") or []:
        artifacts = evidence.get("artifacts") if isinstance(evidence.get("artifacts"), list) else []
        source_id = str(evidence.get("source") or "").strip()
        for artifact in artifacts:
            if not isinstance(artifact, dict):
                continue
            artifact_path = str(artifact.get("path") or "").strip()
            if not artifact_path:
                continue
            persisted = register_file_artifact(
                task_id=task_id,
                session_id=session_id,
                worker_run_id=worker_run_id,
                artifact_type="python_sandbox_file",
                title=str(artifact.get("title") or Path(artifact_path).name),
                artifact_path=artifact_path,
                json_content={
                    "media_type": artifact.get("media_type"),
                    "artifact_kind": artifact.get("artifact_kind"),
                    "file_name": artifact.get("file_name") or Path(artifact_path).name,
                    "worker_name": worker_name,
                    "source_id": source_id,
                },
                evidence_refs=[source_id] if source_id else [],
            )
            attachments.append(_normalize_attachment_payload(persisted))
    return attachments


@langsmith_traceable(name="run_research_task", run_type="chain")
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
    config = {
        "configurable": {"thread_id": task_id},
        "tags": ["economyagent", "research-task"],
        "metadata": {
            "task_id": task_id,
            "persist_history": bool(persist_history),
        },
    }

    final_state: dict[str, Any] = initial_state
    report_attachments: list[dict[str, Any]] = []
    try:
        with langsmith_tracing_context():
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
                    enriched_worker_results = []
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
                        attachments = _persist_worker_file_artifacts(
                            task_id=task_id,
                            session_id=session_id,
                            worker_run_id=worker_run_id,
                            worker_result=worker_result,
                        )
                        if attachments:
                            worker_result = {
                                **worker_result,
                                "artifacts": attachments,
                            }
                            report_attachments.extend(
                                attachment
                                for attachment in attachments
                                if attachment not in report_attachments
                            )
                        enriched_worker_results.append(worker_result)
                    payload["worker_results"] = enriched_worker_results
                    final_state["retriever"] = payload
                    append_event(
                        task_id=task_id,
                        session_id=session_id,
                        event_type="worker_results",
                        payload=payload,
                    )
                elif "writer" in event:
                    payload = _jsonable(event["writer"])
                    report = str(payload.get("report_draft") or payload.get("final_report") or "").strip()
                    if report:
                        retriever_payload = final_state.get("retriever") or {}
                        worker_results = retriever_payload.get("worker_results") or []
                        payload = {**payload, "attachments": list(report_attachments)}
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
                        append_event(
                            task_id=task_id,
                            session_id=session_id,
                            event_type="final_report",
                            payload=payload,
                        )
                        memory_sink = research_memory.persist_task_memory_artifacts(
                            task_id=task_id,
                            query=query,
                            worker_results=worker_results,
                            report=report,
                            session_id=session_id,
                            manager_plan=_jsonable(payload.get("manager_plan") or {}),
                        )
                        append_event(
                            task_id=task_id,
                            session_id=session_id,
                            event_type="memory_sink",
                            payload=_jsonable(memory_sink),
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
                            "current_progress": ["final_report_written", "memory_sunk"],
                            "known_facts": list(
                                dict.fromkeys(
                                    str(item).strip()
                                    for item in (memory_sink.get("semantic_facts") if report else [])
                                    if str(item).strip()
                                )
                            ) if report else [],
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


def get_history_artifact(artifact_id: str):
    return get_artifact(artifact_id)
