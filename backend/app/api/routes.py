from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.research.service import (
    get_history_task,
    get_history_tasks,
    get_task_event_stream,
    run_research_task,
)

router = APIRouter()


class ResearchRequest(BaseModel):
    query: str
    depth: str = "deep"
    task_id: str | None = None


async def _run_research_task_background(task_id: str, query: str) -> None:
    try:
        await run_research_task(task_id=task_id, query=query, persist_history=True)
    except Exception:
        # The service already persisted the failure state; keep the background task quiet.
        return


@router.post("/research/task")
async def create_research_task(request: ResearchRequest):
    """
    Submits a new financial research task.
    """
    task_id = str(request.task_id or uuid.uuid4())
    asyncio.create_task(_run_research_task_background(task_id, request.query))
    return {"task_id": task_id, "status": "processing"}


@router.get("/research/tasks")
async def list_research_tasks():
    """
    Returns persisted research tasks for the history sidebar.
    """
    return get_history_tasks()


@router.get("/research/task/{task_id}")
async def get_research_task(task_id: str):
    """
    Returns one persisted task with messages, events, and worker runs.
    """
    detail = get_history_task(task_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return detail


@router.get("/research/stream/{task_id}")
async def stream_research_progress(request: Request, task_id: str):
    """
    Streams the progress of a research task using Server-Sent Events (SSE).
    """

    async def event_generator():
        last_seq = 0
        while True:
            if await request.is_disconnected():
                break

            task = get_history_task(task_id)
            if not task:
                yield {"event": "error", "data": json.dumps({"error": "Task not found."})}
                break

            current_events = get_task_event_stream(task_id, after_seq=last_seq)
            if current_events:
                for evt in current_events:
                    payload = evt.get("payload") or {}
                    yield {"event": evt["event_type"], "data": json.dumps(payload, ensure_ascii=False)}
                    last_seq = int(evt.get("seq") or last_seq)
                continue

            if task["task"]["status"] in ["completed", "failed"]:
                yield {"event": "done", "data": json.dumps({"status": task["task"]["status"]})}
                break

            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())
