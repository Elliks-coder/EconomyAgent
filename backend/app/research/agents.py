from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from app.core.llm import get_llm
from app.research.compact import incremental_compact
from app.graph.state import RetrievedContext, SubQuery
from app.tools.fin_api import format_fin_results, get_combined_fin_info
from app.tools.graph_neo4j import search_graph
from app.tools.vector_qdrant import search_vector
from app.tools.web_search import format_tavily_results, search_web


def _to_text(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        return json.dumps(response, ensure_ascii=False)
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    return str(response)


def _jsonish_loads(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {}
    return {}


def _normalize_tools(tools: Iterable[str] | None) -> list[str]:
    out: list[str] = []
    for tool in tools or []:
        t = str(tool or "").strip().lower()
        if t and t not in out:
            out.append(t)
    return out


def _compact_contexts(results: Sequence[dict[str, Any]]) -> list[RetrievedContext]:
    contexts: list[RetrievedContext] = []
    for item in results or []:
        if not item:
            continue
        content = str(item.get("content") or "").strip()
        source = str(item.get("source") or "").strip()
        if not content or not source:
            continue
        contexts.append(
            RetrievedContext(
                content=content,
                source=source,
                score=float(item.get("score") or 0.0),
                published_at=item.get("published_at"),
            )
        )
    return contexts


async def execute_tool(tool_name: str, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
    tool = str(tool_name or "").strip().lower()
    q = str(query or "").strip()
    if not q:
        return []

    if tool == "web":
        results = await asyncio.to_thread(search_web, q, max_results=limit)
        return format_tavily_results(results)
    if tool == "vector":
        return await asyncio.to_thread(search_vector, q, max_results=limit)
    if tool == "graph":
        return await asyncio.to_thread(search_graph, q, max_results=limit)
    if tool == "fin_api":
        ticker = _extract_ticker(q)
        data = await asyncio.to_thread(get_combined_fin_info, ticker)
        return [
            {
                "content": format_fin_results(data, ticker),
                "source": f"fin_api:{ticker}",
                "score": 0.9,
                "published_at": None,
            }
        ]
    return []


def _extract_ticker(query: str) -> str:
    parts = [p.strip("()[],. ") for p in str(query or "").split() if p.strip()]
    return parts[-1] if parts else "AAPL"


def _manager_prompt(
    *,
    original_query: str,
    memory_summary: str,
    previous_plan: dict[str, Any] | None = None,
    critique: dict[str, Any] | None = None,
    iteration: int,
    max_reflections: int,
    max_workers: int,
) -> str:
    return f"""
You are a research manager agent for a deep-research system.
You ONLY orchestrate. Do not use external tools.

Goal:
- Decompose the user's query into disjoint, precise sub-questions.
- Decide how many worker agents are needed.
- For each worker, specify a tool whitelist from: web, vector, graph, fin_api.
- Keep the plan fine-grained and decoupled.
- If the plan is weak, revise it. You may reflect at most {max_reflections} times.

Current iteration: {iteration}/{max_reflections}
Maximum workers allowed: {max_workers}

User query:
{original_query}

Task memory summary:
{memory_summary or "None"}

Previous plan:
{json.dumps(previous_plan or {}, ensure_ascii=False)}

Critique:
{json.dumps(critique or {}, ensure_ascii=False)}

Return STRICT JSON with keys:
- needs_revision: boolean
- worker_count: integer
- acceptance_criteria: list[str]
- worker_tasks: list of objects with keys:
  - name
  - sub_query
  - tools (list of tool names)
  - expected_output
  - priority
- rationale: string
"""


async def plan_research_task(
    *,
    original_query: str,
    memory_summary: str = "",
    llm: Any | None = None,
    max_reflections: int = 3,
    max_workers: int = 5,
) -> dict[str, Any]:
    manager_llm = llm or get_llm(temperature=0.0, max_retries=1)
    previous_plan: dict[str, Any] | None = None
    critique: dict[str, Any] | None = None
    final_plan: dict[str, Any] = {}

    for iteration in range(1, max(1, int(max_reflections)) + 1):
        prompt = _manager_prompt(
            original_query=original_query,
            memory_summary=memory_summary,
            previous_plan=previous_plan,
            critique=critique,
            iteration=iteration,
            max_reflections=max_reflections,
            max_workers=max_workers,
        )
        raw = manager_llm.invoke(prompt)
        parsed = raw if isinstance(raw, dict) else _jsonish_loads(_to_text(raw))

        plan = parsed.get("plan") if isinstance(parsed, dict) and isinstance(parsed.get("plan"), dict) else parsed
        if not isinstance(plan, dict):
            plan = {}
        final_plan = plan
        final_plan.setdefault("worker_tasks", [])
        final_plan.setdefault("acceptance_criteria", [])
        final_plan.setdefault("worker_count", len(final_plan.get("worker_tasks") or []))
        final_plan["worker_count"] = min(
            max(1, int(final_plan.get("worker_count") or len(final_plan.get("worker_tasks") or []) or 1)),
            max(1, int(max_workers)),
        )
        final_plan["worker_tasks"] = final_plan.get("worker_tasks") or []

        critique = {}
        if isinstance(parsed, dict):
            critique = parsed.get("reflection") if isinstance(parsed.get("reflection"), dict) else {}
            if not critique and isinstance(parsed.get("critique"), dict):
                critique = parsed.get("critique")

        needs_revision = bool(
            final_plan.get("needs_revision")
            or (isinstance(parsed, dict) and parsed.get("needs_revision"))
            or (isinstance(critique, dict) and critique.get("needs_revision"))
        )
        if not needs_revision:
            break
        previous_plan = final_plan

    final_plan["manager_reflection_count"] = min(max_reflections, iteration)
    final_plan["worker_count"] = min(
        final_plan.get("worker_count") or len(final_plan.get("worker_tasks") or []) or 1,
        max_workers,
    )
    return final_plan


def _worker_prompt(
    *,
    task_id: str,
    worker_name: str,
    sub_query: str,
    allowed_tools: Sequence[str],
    memory_summary: str,
    evidence: Sequence[dict[str, Any]],
    reflection: dict[str, Any] | None = None,
) -> str:
    return f"""
You are a worker research agent operating inside a multi-agent research system.
You may ONLY use the allowed tools for this task.

Task ID: {task_id}
Worker: {worker_name}
Sub-question: {sub_query}
Allowed tools: {json.dumps(list(allowed_tools), ensure_ascii=False)}

Task memory summary:
{memory_summary or "None"}

Evidence gathered so far:
{json.dumps(list(evidence), ensure_ascii=False)}

Reflection from prior step:
{json.dumps(reflection or {}, ensure_ascii=False)}

First, inspect whether the evidence is sufficient and note any gaps.
Then produce a compact JSON object with:
- summary: string
- confidence: float 0-1
- open_questions: list[str]
- evidence_ids: list[str]
- key_findings: list[str]
"""


async def run_worker_task(
    *,
    task_id: str,
    worker_name: str,
    sub_query: str,
    allowed_tools: Sequence[str],
    llm: Any | None = None,
    memory_summary: str = "",
    max_tool_results_per_tool: int = 3,
) -> dict[str, Any]:
    worker_llm = llm or get_llm(temperature=0.0, max_retries=1)
    tools = _normalize_tools(allowed_tools)
    evidence: list[dict[str, Any]] = []
    for tool in tools:
        tool_results = await execute_tool(tool, sub_query, limit=max_tool_results_per_tool)
        evidence.extend(tool_results)

    evidence_contexts = _compact_contexts(evidence)
    evidence_payload = [
        {
            "source": ctx.source,
            "content": ctx.content,
            "score": ctx.score,
            "published_at": ctx.published_at,
        }
        for ctx in evidence_contexts
    ]

    reflection_prompt = _worker_prompt(
        task_id=task_id,
        worker_name=worker_name,
        sub_query=sub_query,
        allowed_tools=tools,
        memory_summary=memory_summary,
        evidence=evidence_payload,
        reflection=None,
    )
    reflection_raw = worker_llm.invoke(reflection_prompt)
    reflection = reflection_raw if isinstance(reflection_raw, dict) else _jsonish_loads(_to_text(reflection_raw))

    compact = incremental_compact(
        previous_compact={},
        current_context_window={
            "task_id": task_id,
            "worker_name": worker_name,
            "sub_query": sub_query,
            "allowed_tools": tools,
            "memory_summary": memory_summary,
            "evidence": evidence_payload,
            "reflection": reflection,
        },
        llm=worker_llm,
        compact_kind="worker",
    )

    compact.setdefault("summary", "")
    compact.setdefault("confidence", 0.0)
    compact.setdefault("open_questions", [])
    compact.setdefault("evidence_ids", [])
    compact.setdefault("key_findings", [])

    return {
        "worker_name": worker_name,
        "sub_query": sub_query,
        "status": "completed",
        "allowed_tools": tools,
        "raw_evidence": evidence_payload,
        "reflection": reflection,
        "compact": compact,
    }


def _synthesis_prompt(
    *,
    original_query: str,
    memory_summary: str,
    worker_results: Sequence[dict[str, Any]],
) -> str:
    return f"""
You are the final synthesis agent for a financial deep-research task.
Use the worker outputs to write a concise but rigorous markdown report.
Every factual claim must cite source ids from the worker outputs.

Original query:
{original_query}

Task memory summary:
{memory_summary or "None"}

Worker outputs:
{json.dumps(list(worker_results), ensure_ascii=False)}

Return a markdown report with sections and inline citations in the form:
[Source ID: ...]
"""


def _collect_known_source_ids(worker_results: Sequence[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for result in worker_results or []:
        for src in (result.get("compact", {}) or {}).get("evidence_ids", []) or []:
            if src:
                ids.add(str(src))
        for evidence in result.get("raw_evidence", []) or []:
            src = str(evidence.get("source") or "").strip()
            if src:
                ids.add(src)
    return ids


def _repair_citations(llm: Any, prompt: str, known_source_ids: set[str]) -> str:
    raw = llm.invoke(
        f"""{prompt}

Known source ids:
{sorted(known_source_ids)}

Please revise the report so every non-trivial claim is cited with at least one known source id.
"""
    )
    return _to_text(raw).strip()


async def synthesize_task_report(
    *,
    original_query: str,
    worker_results: Sequence[dict[str, Any]],
    memory_summary: str = "",
    llm: Any | None = None,
) -> str:
    synthesis_llm = llm or get_llm(temperature=0.0, max_retries=1)
    prompt = _synthesis_prompt(
        original_query=original_query,
        memory_summary=memory_summary,
        worker_results=worker_results,
    )
    raw = synthesis_llm.invoke(prompt)
    report = _to_text(raw).strip()

    known_source_ids = _collect_known_source_ids(worker_results)
    if known_source_ids and "[Source ID:" not in report:
        report = _repair_citations(synthesis_llm, report, known_source_ids)
    return report
