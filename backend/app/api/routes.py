from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.research.service import (
    get_history_artifact,
    get_history_task,
    get_history_tasks,
    get_task_event_stream,
    run_research_task,
)
from app.research.store import upsert_task
from app.core.langsmith import get_langsmith_status
from app.eval.langsmith_datasets import (
    create_dataset_examples_from_task,
    create_langsmith_dataset,
    create_langsmith_examples,
    list_langsmith_datasets,
    list_langsmith_examples,
)

router = APIRouter()


class ResearchRequest(BaseModel):
    query: str
    depth: str = "deep"
    task_id: str | None = None


class LangSmithDatasetRequest(BaseModel):
    name: str
    description: str | None = None


class LangSmithExampleItem(BaseModel):
    inputs: dict[str, Any]
    outputs: dict[str, Any] = {}
    metadata: dict[str, Any] = {}


class LangSmithExamplesRequest(BaseModel):
    examples: list[LangSmithExampleItem]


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
    upsert_task(
        task_id=task_id,
        title=str(request.query or "")[:80].strip() or None,
        root_query=request.query,
        status="pending",
    )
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


@router.get("/research/artifact/{artifact_id}/file")
async def get_research_artifact_file(artifact_id: str):
    artifact = get_history_artifact(artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found")

    artifact_path = Path(str(artifact.get("artifact_path") or "")).resolve()
    if not artifact_path.exists() or not artifact_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact file not found")

    json_content = artifact.get("json_content") if isinstance(artifact.get("json_content"), dict) else {}
    media_type = json_content.get("media_type")
    filename = json_content.get("file_name") or artifact_path.name
    return FileResponse(path=artifact_path, media_type=media_type, filename=filename)


@router.get("/langsmith/status")
async def langsmith_status():
    return get_langsmith_status()


@router.get("/langsmith/datasets")
async def langsmith_datasets(limit: int = 20):
    try:
        return list_langsmith_datasets(limit=limit)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/langsmith/datasets")
async def create_langsmith_dataset_route(request: LangSmithDatasetRequest):
    try:
        return create_langsmith_dataset(request.name, request.description)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/langsmith/datasets/{dataset_name}/examples")
async def langsmith_examples(dataset_name: str, limit: int = 20):
    try:
        return list_langsmith_examples(dataset_name, limit=limit)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/langsmith/datasets/{dataset_name}/examples")
async def create_langsmith_examples_route(dataset_name: str, request: LangSmithExamplesRequest):
    try:
        payload = [example.model_dump() for example in request.examples]
        return create_langsmith_examples(dataset_name, payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/langsmith/datasets/{dataset_name}/from-task/{task_id}")
async def export_task_to_langsmith_dataset(dataset_name: str, task_id: str):
    try:
        return create_dataset_examples_from_task(dataset_name, task_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/research/stream/{task_id}")
async def stream_research_progress(request: Request, task_id: str):
    """
    Streams the progress of a research task using Server-Sent Events (SSE).
    """

    async def event_generator():
        last_seq = 0
        missing_task_retries = 0
        while True:
            if await request.is_disconnected():
                break

            task = get_history_task(task_id)
            if not task:
                missing_task_retries += 1
                if missing_task_retries <= 20:
                    await asyncio.sleep(0.5)
                    continue
                yield {"event": "error", "data": json.dumps({"error": "Task not found."})}
                break
            missing_task_retries = 0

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
