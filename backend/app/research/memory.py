from __future__ import annotations

import inspect
import json
import re
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from qdrant_client.models import FieldCondition, Filter, MatchValue
from dataclasses import dataclass, field

from app.core.config import settings
from app.ingest.entities.company_registry import CompanyRegistry, load_company_registry_from_json
from app.ingest.entities.extract import extract_entities
from app.ingest.stores import neo4j_store, qdrant_store
from app.research import store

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


def _stable_memory_doc_id(*, task_id: str, text: str, title: str = "", source: str = "") -> str:
    seed = "||".join(
        [
            str(task_id or "").strip(),
            str(title or "").strip(),
            str(source or "").strip(),
            str(text or "").strip(),
        ]
    )
    return f"episodic:{uuid.uuid5(uuid.NAMESPACE_URL, seed)}"


def _stable_semantic_key(
    *,
    content: str,
    subject: str | None = None,
    relation: str | None = None,
    object: str | None = None,
    source_task_id: str | None = None,
    key: str | None = None,
) -> str:
    key = str(key or "").strip()
    if key:
        return key

    seed = "||".join(
        [
            str(content or "").strip(),
            str(subject or "").strip(),
            str(relation or "").strip(),
            str(object or "").strip(),
            str(source_task_id or "").strip(),
        ]
    )
    return f"semantic:{uuid.uuid5(uuid.NAMESPACE_URL, seed)}"


def _call_recall_episodic_memory(
    query: str,
    *,
    task_id: str,
    limit: int,
) -> list[dict[str, Any]]:
    signature = inspect.signature(recall_episodic_memory)
    if "task_id" in signature.parameters:
        return recall_episodic_memory(query, task_id=task_id, limit=limit)
    return recall_episodic_memory(query, limit=limit)


def store_episodic_memory(
    *,
    task_id: str,
    text: str,
    title: str | None = None,
    memory_id: str | None = None,
    source: str | None = None,
    published_at: str | None = None,
    company_nodes: list[str] | None = None,
    evidence_refs: list[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    chunk_kind: str = "episodic_memory",
) -> list[str]:
    payload_text = str(text or "").strip()
    if not payload_text:
        return []

    doc_id = str(memory_id or _stable_memory_doc_id(task_id=task_id, text=payload_text, title=title or "", source=source or ""))
    return qdrant_store.upsert_text_chunks(
        doc_id=doc_id,
        title=str(title or payload_text[:80]).strip() or payload_text[:80],
        chunks=[payload_text],
        chunk_metadatas=[
            {
                "chunk_kind": chunk_kind,
                "chunk_index": 0,
            }
        ],
        payload_common={
            "memory_type": "episodic",
            "task_id": str(task_id),
            "source": str(source or "").strip() or None,
            "published_at": str(published_at or "").strip() or None,
            "company_nodes": [str(code).strip() for code in (company_nodes or []) if str(code).strip()],
            "evidence_refs": [str(ref).strip() for ref in (evidence_refs or []) if str(ref).strip()],
            "metadata": dict(metadata or {}),
        },
        collection_name=settings.EPISODIC_QDRANT_COLLECTION,
    )


def recall_episodic_memory(query: str, *, task_id: str | None = None, limit: int = 3) -> list[dict[str, Any]]:
    q = str(query or "").strip()
    if not q:
        return []
    q_filter = None
    if task_id:
        q_filter = Filter(
            must=[
                FieldCondition(
                    key="task_id",
                    match=MatchValue(value=str(task_id)),
                )
            ]
        )
    return qdrant_store.search_text_chunks(
        q,
        max_results=limit,
        collection_name=settings.EPISODIC_QDRANT_COLLECTION,
        query_filter=q_filter,
        seed_demo=False,
    )


def store_semantic_memory(
    *,
    content: str,
    subject: str | None = None,
    relation: str | None = None,
    object: str | None = None,
    key: str | None = None,
    memory_kind: str = "fact",
    source_task_id: str | None = None,
    confidence: float | None = None,
    evidence_refs: list[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    semantic_key = _stable_semantic_key(
        content=content,
        subject=subject,
        relation=relation,
        object=object,
        source_task_id=source_task_id,
        key=key,
    )
    return neo4j_store.upsert_semantic_memory(
        key=semantic_key,
        content=str(content or "").strip(),
        subject=subject,
        relation=relation,
        object=object,
        kind=memory_kind,
        source_task_id=source_task_id,
        confidence=confidence,
        evidence_refs=evidence_refs,
        props=dict(metadata or {}),
    )


def recall_semantic_memory(query: str, *, limit: int = 3) -> list[dict[str, Any]]:
    q = str(query or "").strip()
    if not q:
        return []
    return neo4j_store.search_semantic_memory(q, max_results=limit)


@lru_cache(maxsize=1)
def _memory_company_registry() -> CompanyRegistry:
    repo_root = Path(__file__).resolve().parents[3]
    merged_code_to_name: dict[str, str] = {}
    merged_name_to_code: dict[str, str] = {}

    for fname in ("top50_a_share.json", "top50_tech_a_share.json", "top50_tech_companies.json"):
        path = repo_root / fname
        if not path.exists():
            continue
        try:
            registry = load_company_registry_from_json(path)
        except Exception:
            continue
        merged_code_to_name.update(registry.code_to_name or {})
        merged_name_to_code.update(registry.name_to_code or {})

    return CompanyRegistry(code_to_name=merged_code_to_name, name_to_code=merged_name_to_code)


def _compact_text(text: Any, *, max_chars: int = 400) -> str:
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return ""
    if len(raw) <= max_chars:
        return raw
    return raw[:max_chars].rstrip()


def _extract_company_context(texts: list[str] | tuple[str, ...] | None) -> dict[str, list[str]]:
    combined = "\n".join(
        [str(item or "").strip() for item in (texts or []) if str(item or "").strip()]
    )
    if not combined:
        return {"company_codes": [], "company_names": [], "company_nodes": []}

    entities = extract_entities(combined, registry=_memory_company_registry())
    company_codes = [str(item).strip() for item in (entities.get("company_codes") or []) if str(item).strip()]
    company_names = [str(item).strip() for item in (entities.get("company_names") or []) if str(item).strip()]
    company_nodes: list[str] = []
    for item in company_codes + company_names:
        if item and item not in company_nodes:
            company_nodes.append(item)
    return {
        "company_codes": company_codes,
        "company_names": company_names,
        "company_nodes": company_nodes,
    }


def _pick_subject(company_context: Mapping[str, Any], fallback: str) -> str:
    for value in company_context.get("company_names") or []:
        value = str(value or "").strip()
        if value:
            return value
    for value in company_context.get("company_codes") or []:
        value = str(value or "").strip()
        if value:
            return value
    return _compact_text(fallback, max_chars=80)


def _collect_worker_evidence_refs(worker_result: Mapping[str, Any]) -> list[str]:
    refs: list[str] = []
    compact = worker_result.get("compact") or {}
    for ref in _as_list(compact.get("evidence_ids")):
        ref = str(ref or "").strip()
        if ref and ref not in refs:
            refs.append(ref)
    for item in _as_list(worker_result.get("raw_evidence")):
        if not isinstance(item, Mapping):
            continue
        ref = str(item.get("source") or "").strip()
        if ref and ref not in refs:
            refs.append(ref)
    return refs


def _build_worker_episodic_markdown(*, query: str, worker_result: Mapping[str, Any]) -> str:
    compact = worker_result.get("compact") or {}
    reflection = worker_result.get("reflection") or {}
    evidence = worker_result.get("raw_evidence") or []
    lines = [
        f"# Worker Episode: {worker_result.get('worker_name') or 'worker'}",
        "",
        f"- Task query: {query}",
        f"- Sub-question: {worker_result.get('sub_query') or ''}",
        f"- Status: {worker_result.get('status') or 'completed'}",
        f"- Confidence: {compact.get('confidence') if isinstance(compact, Mapping) else ''}",
        "",
        "## Reflection",
        _compact_text(json.dumps(reflection, ensure_ascii=False, default=str), max_chars=600),
        "",
        "## Summary",
        _compact_text(compact.get("summary") if isinstance(compact, Mapping) else "", max_chars=800),
        "",
        "## Key Findings",
    ]
    for item in _as_list(compact.get("key_findings") if isinstance(compact, Mapping) else []):
        text = _compact_text(item, max_chars=400)
        if text:
            lines.append(f"- {text}")
    if len(lines) == 11:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Evidence",
        ]
    )
    for item in evidence:
        if not isinstance(item, Mapping):
            continue
        lines.append(
            f"- {str(item.get('source') or 'source').strip()} | score={item.get('score') or 0} | "
            f"{_compact_text(item.get('content') or '', max_chars=280)}"
        )
    return "\n".join(lines).strip() + "\n"


def _build_report_episodic_markdown(*, query: str, report: str, worker_results: list[Mapping[str, Any]]) -> str:
    lines = [
        "# Final Research Report",
        "",
        f"- Task query: {query}",
        f"- Worker count: {len(worker_results)}",
        "",
        "## Report",
        report.strip(),
    ]
    return "\n".join(lines).strip() + "\n"


def _build_semantic_candidates(
    *,
    query: str,
    worker_result: Mapping[str, Any],
    report: str | None = None,
) -> list[str]:
    compact = worker_result.get("compact") or {}
    candidates: list[str] = []
    summary = _compact_text(compact.get("summary") if isinstance(compact, Mapping) else "", max_chars=700)
    if summary:
        candidates.append(summary)
    for item in _as_list(compact.get("key_findings") if isinstance(compact, Mapping) else []):
        fact = _compact_text(item, max_chars=700)
        if fact:
            candidates.append(fact)

    if report:
        report_snippet = _compact_text(report, max_chars=700)
        if report_snippet:
            candidates.append(report_snippet)

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)
    return cleaned


def persist_task_memory_artifacts(
    *,
    task_id: str,
    query: str,
    worker_results: list[Mapping[str, Any]] | None,
    report: str,
    session_id: str | None = None,
    manager_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Persist episodic + semantic memory artifacts after a research task completes.
    """
    task_id = str(task_id or "").strip()
    query = str(query or "").strip()
    report = str(report or "").strip()
    worker_results = list(worker_results or [])
    manager_plan = dict(manager_plan or {})

    episodic_ids: list[str] = []
    semantic_keys: list[str] = []
    semantic_facts: list[str] = []
    evidence_refs: list[str] = []

    for worker_result in worker_results:
        if not isinstance(worker_result, Mapping):
            continue

        worker_name = str(worker_result.get("worker_name") or "worker").strip() or "worker"
        sub_query = str(worker_result.get("sub_query") or query).strip()
        compact = worker_result.get("compact") or {}
        confidence = float(compact.get("confidence") or 0.0) if isinstance(compact, Mapping) else 0.0
        refs = _collect_worker_evidence_refs(worker_result)
        for ref in refs:
            if ref not in evidence_refs:
                evidence_refs.append(ref)

        episode_markdown = _build_worker_episodic_markdown(query=query, worker_result=worker_result)
        episode_context = _extract_company_context(
            [
                query,
                sub_query,
                str(compact.get("summary") or "") if isinstance(compact, Mapping) else "",
                json.dumps(compact.get("key_findings") or [], ensure_ascii=False, default=str)
                if isinstance(compact, Mapping)
                else "",
            ]
        )
        episodic_ids.extend(
            store_episodic_memory(
                task_id=task_id,
                text=episode_markdown,
                title=f"{worker_name} worklog",
                source="worker_result",
                published_at=datetime.now(timezone.utc).isoformat(),
                company_nodes=episode_context["company_nodes"],
                evidence_refs=refs,
                metadata={
                    "task_id": task_id,
                    "session_id": session_id,
                    "worker_name": worker_name,
                    "sub_query": sub_query,
                    "source": "worker_result",
                    "manager_plan": manager_plan,
                },
            )
        )

        for fact in _build_semantic_candidates(query=query, worker_result=worker_result):
            semantic_context = _extract_company_context([query, sub_query, fact, report])
            subject = _pick_subject(semantic_context, fallback=query or task_id)
            semantic_fact = _compact_text(fact, max_chars=700)
            if not semantic_fact:
                continue
            semantic_facts.append(semantic_fact)
            semantic_keys.append(
                store_semantic_memory(
                    content=semantic_fact,
                    subject=subject,
                    relation="HAS_RESEARCH_FACT",
                    object=_compact_text(sub_query or query or task_id, max_chars=180),
                    source_task_id=task_id,
                    confidence=confidence,
                    evidence_refs=refs,
                    metadata={
                        "task_id": task_id,
                        "session_id": session_id,
                        "worker_name": worker_name,
                        "sub_query": sub_query,
                        "source": "worker_compact",
                        "manager_plan": manager_plan,
                    },
                )
            )

    if report:
        report_context = _extract_company_context([query, report])
        report_markdown = _build_report_episodic_markdown(query=query, report=report, worker_results=worker_results)
        episodic_ids.extend(
            store_episodic_memory(
                task_id=task_id,
                text=report_markdown,
                title="final report",
                source="final_report",
                published_at=datetime.now(timezone.utc).isoformat(),
                company_nodes=report_context["company_nodes"],
                evidence_refs=evidence_refs,
                metadata={
                    "task_id": task_id,
                    "session_id": session_id,
                    "source": "final_report",
                    "manager_plan": manager_plan,
                },
            )
        )

        report_summary = _compact_text(report, max_chars=900)
        if report_summary:
            semantic_keys.append(
                store_semantic_memory(
                    content=report_summary,
                    subject=_pick_subject(report_context, fallback=query or task_id),
                    relation="HAS_TASK_REPORT",
                    object=_compact_text(query or task_id, max_chars=180),
                    source_task_id=task_id,
                    confidence=0.85,
                    evidence_refs=evidence_refs,
                    metadata={
                        "task_id": task_id,
                        "session_id": session_id,
                        "source": "final_report",
                        "manager_plan": manager_plan,
                    },
                )
            )
            semantic_facts.append(report_summary)

    return {
        "episodic_saved": len(episodic_ids),
        "semantic_saved": len(semantic_keys),
        "episodic_ids": episodic_ids,
        "semantic_keys": semantic_keys,
        "semantic_facts": semantic_facts,
        "evidence_refs": evidence_refs,
    }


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

    episodic_memory = (
        _call_recall_episodic_memory(query, task_id=task_id, limit=episodic_limit)
        if include_episodic
        else []
    )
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
