from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from app.research import store
from app.tools.graph_neo4j import search_graph
from app.tools.vector_qdrant import search_vector

def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def recall_episodic_memory(query: str, *, limit: int = 3) -> list[dict[str, Any]]:
    q = str(query or "").strip()
    if not q:
        return []
    return search_vector(q, max_results=limit)


def recall_semantic_memory(query: str, *, limit: int = 3) -> list[dict[str, Any]]:
    q = str(query or "").strip()
    if not q:
        return []
    return search_graph(q, max_results=limit)


@dataclass(slots=True)
class WorkingMemorySnapshot:
    current_goal: str = ""
    constraints: list[str] = field(default_factory=list)
    current_plan: dict[str, Any] = field(default_factory=dict)
    recent_errors: list[dict[str, Any]] = field(default_factory=list)
    recent_turns: list[dict[str, Any]] = field(default_factory=list)
    last_manager_compact: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "WorkingMemorySnapshot":
        data = dict(value or {})
        return cls(
            current_goal=str(data.get("current_goal") or "").strip(),
            constraints=[str(item).strip() for item in _as_list(data.get("constraints")) if str(item).strip()],
            current_plan=_as_dict(data.get("current_plan")),
            recent_errors=[_as_dict(item) for item in _as_list(data.get("recent_errors"))],
            recent_turns=[_as_dict(item) for item in _as_list(data.get("recent_turns"))],
            last_manager_compact=_as_dict(data.get("last_manager_compact")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_goal": self.current_goal,
            "constraints": list(self.constraints),
            "current_plan": dict(self.current_plan),
            "recent_errors": [dict(item) for item in self.recent_errors],
            "recent_turns": [dict(item) for item in self.recent_turns],
            "last_manager_compact": dict(self.last_manager_compact),
        }


@dataclass(slots=True)
class TaskMemoryState:
    global_goal: str = ""
    global_plan: list[Any] = field(default_factory=list)
    current_progress: list[Any] = field(default_factory=list)
    known_facts: list[Any] = field(default_factory=list)
    open_questions: list[Any] = field(default_factory=list)
    last_report_markdown: str = ""
    last_worker_artifacts: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "TaskMemoryState":
        data = dict(value or {})
        return cls(
            global_goal=str(data.get("global_goal") or "").strip(),
            global_plan=_as_list(data.get("global_plan")),
            current_progress=_as_list(data.get("current_progress")),
            known_facts=_as_list(data.get("known_facts")),
            open_questions=_as_list(data.get("open_questions")),
            last_report_markdown=str(data.get("last_report_markdown") or "").strip(),
            last_worker_artifacts=[_as_dict(item) for item in _as_list(data.get("last_worker_artifacts"))],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_goal": self.global_goal,
            "global_plan": list(self.global_plan),
            "current_progress": list(self.current_progress),
            "known_facts": list(self.known_facts),
            "open_questions": list(self.open_questions),
            "last_report_markdown": self.last_report_markdown,
            "last_worker_artifacts": [dict(item) for item in self.last_worker_artifacts],
        }


def load_manager_memory_bundle(
    *,
    task_id: str,
    query: str,
    include_episodic: bool = False,
    include_semantic: bool = False,
    episodic_limit: int = 3,
    semantic_limit: int = 3,
) -> dict[str, Any]:
    detail = store.get_task_detail(task_id) or {}
    task_row = detail.get("task") or {}

    snapshot_row = store.get_working_memory_snapshot(task_id)
    if snapshot_row and isinstance(snapshot_row.get("snapshot"), dict):
        working_memory = WorkingMemorySnapshot.from_mapping(snapshot_row.get("snapshot")).to_dict()
    else:
        recent_turns = []
        for message in (detail.get("messages") or [])[-5:]:
            role = str(message.get("role") or "").strip()
            content = str(message.get("content") or "").strip()
            if role and content:
                recent_turns.append({"role": role, "content": content})
        working_memory = WorkingMemorySnapshot(
            current_goal=str(task_row.get("root_query") or query or "").strip(),
            constraints=[],
            current_plan={"status": str(task_row.get("status") or "pending")},
            recent_errors=[],
            recent_turns=recent_turns,
            last_manager_compact={},
        ).to_dict()

    state_row = store.get_task_memory_state(task_id)
    if state_row and isinstance(state_row.get("state"), dict):
        task_memory = TaskMemoryState.from_mapping(state_row.get("state")).to_dict()
    else:
        worker_artifacts = [
            {
                "worker_name": item.get("worker_name"),
                "status": item.get("status"),
                "compact": item.get("compact"),
            }
            for item in (detail.get("worker_runs") or [])
        ]
        task_memory = TaskMemoryState(
            global_goal=str(task_row.get("root_query") or query or "").strip(),
            global_plan=[],
            current_progress=[str(task_row.get("status") or "pending")],
            known_facts=[],
            open_questions=[],
            last_report_markdown=str(task_row.get("final_report") or task_row.get("summary") or "").strip(),
            last_worker_artifacts=worker_artifacts,
        ).to_dict()

    episodic_memory = recall_episodic_memory(query, limit=episodic_limit) if include_episodic else []
    semantic_memory = recall_semantic_memory(query, limit=semantic_limit) if include_semantic else []
    bundle = {
        "task_id": str(task_id),
        "query": str(query or "").strip(),
        "working_memory": working_memory,
        "task_memory": task_memory,
        "episodic_memory": episodic_memory,
        "semantic_memory": semantic_memory,
    }
    bundle["summary"] = json.dumps(bundle, ensure_ascii=False, indent=2, default=str)
    return bundle
