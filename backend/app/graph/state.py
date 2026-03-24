from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class SubQuery(BaseModel):
    query: str = Field(..., description="Decomposed sub-query")
    tool_name: str = Field(
        ...,
        description="Recommended tool: web | crawler | vector | graph | fin_api | python_sandbox",
    )
    worker_name: Optional[str] = Field(
        default=None,
        description="Optional worker label assigned by the manager",
    )
    allowed_tools: List[str] = Field(
        default_factory=list,
        description="Explicit tool whitelist assigned to the worker",
    )
    expected_output: Optional[str] = Field(
        default=None,
        description="What the worker should return after reflection/compaction",
    )
    priority: int = Field(default=1, description="Manager-assigned priority")
    done_condition: Optional[str] = Field(
        default=None,
        description="What the worker must verify before the sub-task is considered complete",
    )
    constraints: List[str] = Field(
        default_factory=list,
        description="Task-specific constraints the worker must obey during research",
    )


class RetrievedContext(BaseModel):
    content: str = Field(..., description="Retrieved text snippet")
    source: str = Field(..., description="Source identifier (URL or document ID)")
    score: float = Field(..., description="Relevance score after reranking")
    published_at: Optional[str] = Field(
        None,
        description="Best-effort ISO date/time for recency-aware reranking, e.g. '2026-03-17'",
    )


class AgentState(TypedDict):
    task_id: Optional[str]
    original_query: str
    task_summary: Optional[str]
    working_memory: Dict[str, Any]
    task_memory: Dict[str, Any]
    memory_bundle: Dict[str, Any]
    manager_compact: Dict[str, Any]
    worker_compact: Dict[str, Any]
    persist_history: bool
    manager_plan: Dict[str, Any]
    sub_queries: List[SubQuery]
    worker_tasks: List[Dict[str, Any]]
    worker_results: List[Dict[str, Any]]
    gathered_contexts: List[RetrievedContext]
    report_draft: Optional[str]
    final_report: Optional[str]
    current_iteration: int
    session_id: Optional[str]
    messages: Annotated[list[AnyMessage], add_messages]
