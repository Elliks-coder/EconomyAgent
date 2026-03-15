import json
import uuid
import asyncio
from fastapi import APIRouter, Request
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.graph.workflow import app_graph
from app.core.config import settings

router = APIRouter()

# Simple in-memory storage for active/completed tasks (for demo purposes)
# In production, use Redis or a database.
tasks_db = {}

class ResearchRequest(BaseModel):
    query: str
    depth: str = "deep"

@router.post("/research/task")
async def create_research_task(request: ResearchRequest):
    """
    Submits a new financial research task.
    """
    task_id = str(uuid.uuid4())
    
    # Initialize the state and kick off the background processing
    tasks_db[task_id] = {
        "status": "processing",
        "query": request.query,
        "events": [], # Store SSE events to be streamed
        "report": None
    }
    
    # Run the graph asynchronously in the background
    asyncio.create_task(run_graph_and_record_events(task_id, request.query))
    
    return {"task_id": task_id, "status": "processing"}

async def run_graph_and_record_events(task_id: str, query: str):
    """
    Runs the LangGraph workflow and records state changes as events for SSE.
    """
    initial_state = {
        "original_query": query,
        "sub_queries": [],
        "gathered_contexts": [],
        "report_draft": None,
        "current_iteration": 0,
        "messages": []
    }
    
    config = {"configurable": {"thread_id": task_id}}
    
    try:
        # Langgraph async stream returns events from each node
        async for event in app_graph.astream(initial_state, config=config):
            # The event is typically a dict mapping node names to their output state updates
            if "planner" in event:
                tasks_db[task_id]["events"].append({
                    "event": "thought",
                    "data": json.dumps({"message": "正在拆解分析问题...", "details": [sq.query for sq in event["planner"]["sub_queries"]]})
                })
            
            elif "retriever" in event:
                count = len(event["retriever"]["gathered_contexts"])
                tasks_db[task_id]["events"].append({
                    "event": "tool",
                    "data": json.dumps({"message": f"多路检索完成，共找到 {count} 条相关上下文片段。"})
                })
                
            elif "writer" in event:
                report = event["writer"]["report_draft"]
                tasks_db[task_id]["report"] = report
                tasks_db[task_id]["events"].append({
                    "event": "result",
                    "data": json.dumps({"report": report})
                })
                
        tasks_db[task_id]["status"] = "completed"
        
    except Exception as e:
        tasks_db[task_id]["status"] = "failed"
        tasks_db[task_id]["events"].append({
            "event": "error",
            "data": json.dumps({"error": str(e)})
        })

@router.get("/research/stream/{task_id}")
async def stream_research_progress(request: Request, task_id: str):
    """
    Streams the progress of a research task using Server-Sent Events (SSE).
    """
    async def event_generator():
        last_index = 0
        while True:
            # If client disconnects, stop streaming
            if await request.is_disconnected():
                break
                
            task = tasks_db.get(task_id)
            if not task:
                yield {"event": "error", "data": json.dumps({"error": "Task not found."})}
                break
                
            current_events = task["events"]
            # Yield any new events that have been added
            while last_index < len(current_events):
                evt = current_events[last_index]
                yield {"event": evt["event"], "data": evt["data"]}
                last_index += 1
                
            if task["status"] in ["completed", "failed"]:
                # If finished, yield closing event and break
                yield {"event": "done", "data": json.dumps({"status": task["status"]})}
                break
                
            # Wait a moment before checking again
            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())
