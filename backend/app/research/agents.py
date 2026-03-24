from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Iterable, Sequence

from app.core.config import settings
from app.core.llm import get_compact_llm, get_llm
from app.core.langsmith import langsmith_traceable
from app.research.compact import extract_worker_compact
from app.graph.state import RetrievedContext, SubQuery
from app.tools.crawler import crawl_web
from app.tools.fin_api import format_fin_results, get_combined_fin_info
from app.tools.graph_neo4j import search_graph
from app.tools.python_sandbox import format_python_sandbox_result, run_python_sandbox
from app.tools.query_utils import compact_focus_items, compact_search_query, normalize_search_text
from app.tools.vector_qdrant import search_vector
from app.tools.web_search import format_tavily_results, search_web

DEFAULT_TOOL_TIMEOUT_SECONDS = 12.0
TOOL_TIMEOUT_SECONDS: dict[str, float] = {
    "web": 18.0,
    "crawler": 20.0,
    "vector": 15.0,
    "graph": 10.0,
    "fin_api": 12.0,
    "python_sandbox": 90.0,
}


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


def _augment_manager_tools(tools: Iterable[str] | None) -> list[str]:
    normalized = _normalize_tools(tools)
    if "web" in normalized and "crawler" not in normalized:
        insert_at = normalized.index("web") + 1
        normalized.insert(insert_at, "crawler")
    if "python_sandbox" in normalized:
        normalized = [tool for tool in normalized if tool != "python_sandbox"] + ["python_sandbox"]
    return normalized


def _should_keep_fin_api(*, sub_query: str, done_condition: str, tools: Sequence[str]) -> bool:
    normalized_tools = _normalize_tools(tools)
    if "fin_api" not in normalized_tools:
        return False

    text = f"{sub_query} {done_condition}".lower()
    market_metric_markers = (
        "股价",
        "市值",
        "估值",
        "市盈率",
        "price",
        "market cap",
        "valuation",
        "p/e",
        "pe ratio",
        "52-week",
        "trend chart",
        "收益率",
        "回报率",
    )
    disclosure_markers = (
        "annual report",
        "interim report",
        "earnings call",
        "investor presentation",
        "guidance",
        "official disclosure",
        "财报",
        "年报",
        "半年报",
        "季报",
        "公告",
        "业绩说明",
        "投资者关系",
        "披露",
        "业绩指引",
    )

    if any(marker in text for marker in market_metric_markers):
        return True
    if any(marker in text for marker in disclosure_markers):
        return False
    return len(normalized_tools) == 1


def _normalize_string_list(values: Iterable[Any] | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)):
        values = [values]
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text:
            out.append(text)
    return out


def _compact_retry_focus(values: Iterable[Any] | None, *, max_items: int = 3, item_max_chars: int = 72) -> list[str]:
    return compact_focus_items(_normalize_string_list(values), max_items=max_items, item_max_chars=item_max_chars)


def _normalize_worker_task_contract(task: dict[str, Any], *, index: int, original_query: str) -> dict[str, Any]:
    allowed_tools = _augment_manager_tools(task.get("allowed_tools") or task.get("tools"))
    sub_query = str(task.get("sub_query") or original_query).strip() or original_query
    done_condition = str(task.get("done_condition") or task.get("expected_output") or "").strip()
    if not done_condition:
        done_condition = f"收集足够证据后，能够直接回答子问题：{sub_query}"
    if "fin_api" in allowed_tools and not _should_keep_fin_api(sub_query=sub_query, done_condition=done_condition, tools=allowed_tools):
        allowed_tools = [tool for tool in allowed_tools if tool != "fin_api"]
        if "web" not in allowed_tools:
            allowed_tools.insert(0, "web")
        allowed_tools = _augment_manager_tools(allowed_tools)
    constraints = _normalize_string_list(task.get("constraints") or [])
    return {
        "worker_name": str(task.get("worker_name") or task.get("name") or f"worker-{index}").strip() or f"worker-{index}",
        "sub_query": sub_query,
        "allowed_tools": allowed_tools or ["web", "crawler", "vector"],
        "done_condition": done_condition,
        "constraints": constraints,
    }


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


def _serialize_evidence(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for item in results or []:
        if not item:
            continue
        content = str(item.get("content") or "").strip()
        source = str(item.get("source") or "").strip()
        if not content or not source:
            continue
        payload = {
            "source": source,
            "content": content,
            "score": float(item.get("score") or 0.0),
            "published_at": item.get("published_at"),
        }
        artifacts = item.get("artifacts")
        if isinstance(artifacts, list) and artifacts:
            payload["artifacts"] = [
                artifact
                for artifact in artifacts
                if isinstance(artifact, dict) and str(artifact.get("path") or "").strip()
            ]
        serialized.append(payload)
    return serialized


def _merge_unique_evidence(existing: list[dict[str, Any]], batch: Sequence[dict[str, Any]]) -> int:
    seen = {
        (
            str(item.get("source") or "").strip(),
            str(item.get("content") or "").strip(),
        )
        for item in existing
        if isinstance(item, dict)
    }
    added = 0
    for item in batch or []:
        if not isinstance(item, dict):
            continue
        key = (
            str(item.get("source") or "").strip(),
            str(item.get("content") or "").strip(),
        )
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        existing.append(item)
        added += 1
    return added


@langsmith_traceable(name="execute_tool", run_type="tool")
async def execute_tool(
    tool_name: str,
    query: str,
    *,
    limit: int = 3,
    context_evidence: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    tool = str(tool_name or "").strip().lower()
    q = str(query or "").strip()
    if not q:
        return []

    if tool == "web":
        results = await asyncio.to_thread(search_web, q, max_results=limit)
        return format_tavily_results(results)
    if tool == "crawler":
        return await asyncio.to_thread(crawl_web, q, max_results=limit)
    if tool == "vector":
        return await asyncio.to_thread(search_vector, q, max_results=limit)
    if tool == "graph":
        return await asyncio.to_thread(search_graph, q, max_results=limit)
    if tool == "fin_api":
        data = await asyncio.to_thread(get_combined_fin_info, q)
        if not data:
            return []
        ticker = str(data.get("resolved_symbol") or data.get("symbol") or q).strip() or q
        content = format_fin_results(data, ticker).strip()
        if not content or content.startswith("Could not retrieve financial data"):
            return []
        return [
            {
                "content": content,
                "source": f"fin_api:{ticker}",
                "score": 0.9,
                "published_at": None,
            }
        ]
    if tool == "python_sandbox":
        result = await asyncio.to_thread(run_python_sandbox, q, context_evidence=context_evidence)
        return format_python_sandbox_result(result)
    return []


def _tool_timeout_seconds(tool_name: str, override: float | None = None) -> float | None:
    if override is not None:
        return float(override)
    if bool(settings.RESEARCH_DISABLE_OUTER_TOOL_TIMEOUTS):
        return None
    tool = str(tool_name or "").strip().lower()
    return float(TOOL_TIMEOUT_SECONDS.get(tool, DEFAULT_TOOL_TIMEOUT_SECONDS))


async def _execute_tool_with_timeout(
    tool_name: str,
    query: str,
    *,
    limit: int = 3,
    timeout_seconds: float | None = None,
    context_evidence: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    try:
        effective_timeout = _tool_timeout_seconds(tool_name, timeout_seconds)
        execute_kwargs: dict[str, Any] = {"limit": limit}
        if context_evidence is not None:
            execute_kwargs["context_evidence"] = context_evidence
        coroutine = execute_tool(tool_name, query, **execute_kwargs)
        if effective_timeout is None or effective_timeout <= 0:
            return await coroutine
        return await asyncio.wait_for(coroutine, timeout=effective_timeout)
    except asyncio.TimeoutError:
        effective_timeout = _tool_timeout_seconds(tool_name, timeout_seconds)
        if effective_timeout is None:
            print(f"Tool '{tool_name}' timed out for query '{query}'")
        else:
            print(f"Tool '{tool_name}' timed out after {effective_timeout:.1f}s for query '{query}'")
        return []
    except Exception as exc:
        print(f"Error running tool '{tool_name}' for query '{query}': {exc}")
        return []


def _extract_ticker(query: str) -> str:
    return str(query or "").strip()


def _prioritize_tool_order(tool_order: Sequence[str], *, allowed_tools: Sequence[str] | None = None) -> list[str]:
    allowed = _normalize_tools(allowed_tools or tool_order) or ["vector"]
    ordered = [tool for tool in _normalize_tools(tool_order) if tool in allowed]
    if not ordered:
        ordered = list(allowed)

    if "crawler" in ordered and "web" in ordered:
        ordered = [tool for tool in ordered if tool != "crawler"]
        ordered.insert(ordered.index("web") + 1, "crawler")

    if "python_sandbox" in ordered:
        ordered = [tool for tool in ordered if tool != "python_sandbox"] + ["python_sandbox"]

    return ordered


def _evidence_needs_crawler_followup(
    evidence: Sequence[dict[str, Any]],
    *,
    allowed_tools: Sequence[str],
) -> bool:
    tools = _normalize_tools(allowed_tools)
    if "crawler" not in tools or "web" not in tools:
        return False

    web_like = [
        item
        for item in evidence or []
        if str(item.get("source") or "").strip()
        and str(item.get("source") or "").strip().startswith(("http://", "https://", "web:"))
    ]
    if not web_like:
        return False

    long_form_hits = [
        item
        for item in web_like
        if len(str(item.get("content") or "").strip()) >= 450
        or bool(item.get("artifacts"))
    ]
    return not long_form_hits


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
You are the manager agent for a financial deep-research system.
You ONLY orchestrate research. Do not use external tools and do not write the final report.

Goal:
- Decompose the user's query into disjoint, precise, execution-ready sub-questions.
- Decide the minimum number of workers needed to fully answer the query.
- For each worker, specify an allowed tool whitelist from: web, crawler, vector, graph, fin_api, python_sandbox.
- For each worker, define a strict done_condition and explicit constraints.
- Ensure the full set of worker tasks covers the user's question without material overlap or blind spots.
- If the plan is weak, revise it. You may reflect at most {max_reflections} times.

Planning standards:
- Each sub_query must be concrete, not vague. Include the company / topic / time scope whenever possible.
- Each worker should own one primary angle only, for example: financial performance, strategic initiatives, competitive landscape, market / product evidence, or risks / unknowns.
- Avoid duplicate workers that would gather the same evidence in slightly different wording.
- Prefer 2-4 workers unless the query truly requires more breadth.
- Choose tools intentionally:
  - web: latest external facts, news, commentary, public disclosures
  - crawler: fetch and extract full webpage body from candidate URLs when search snippets are insufficient
  - vector: internal knowledge base / prior ingested documents
  - graph: entity relations, event links, company / product / industry connections
  - fin_api: market / financial metrics and ticker-linked facts
  - python_sandbox: computation, scenario analysis, financial modeling, charting, and code-based transformation using already collected evidence
- For company strategy, technology roadmap, overseas expansion, risk, and disclosure-heavy tasks, prefer pairing web with crawler so workers can move from search hits into full-page evidence.
- If a worker needs modeling or charting, keep python_sandbox in the allowed list but only after data-gathering tools.
- done_condition must be verifiable. Bad: "understand the topic". Good: "confirm revenue trend, margin direction, and at least two drivers with evidence".
- constraints should reduce drift and low-quality evidence. Examples: "prioritize latest disclosures", "focus on 2025 onwards", "do not rely on a single source family", "stay within the named company".

Reflection standards:
- If the worker set misses an important dimension, set needs_revision=true.
- If a worker's done_condition is too soft or constraints are missing, set needs_revision=true.
- If tasks overlap heavily, set needs_revision=true.
- If the plan would likely produce a shallow report, set needs_revision=true.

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
  - worker_name
  - sub_query
  - allowed_tools (list of tool names)
  - done_condition
  - constraints (list[str])
- rationale: string

Output rules:
- Return JSON only. No prose outside JSON.
- Every worker_task must be directly executable by a worker without extra interpretation.
- Keep constraints short, concrete, and enforceable.
"""


@langsmith_traceable(name="plan_research_task", run_type="chain")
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
        final_plan = dict(plan)
        final_plan.setdefault("worker_tasks", [])
        final_plan.setdefault("acceptance_criteria", [])
        normalized_tasks = [
            _normalize_worker_task_contract(task, index=idx, original_query=original_query)
            for idx, task in enumerate(final_plan.get("worker_tasks") or [], start=1)
            if isinstance(task, dict)
        ]
        if not normalized_tasks:
            normalized_tasks = [
                _normalize_worker_task_contract(
                    {
                        "worker_name": "worker-1",
                        "sub_query": original_query,
                        "allowed_tools": ["web", "crawler", "vector"],
                        "done_condition": f"收集足够证据后，能够直接回答原问题：{original_query}",
                        "constraints": [],
                    },
                    index=1,
                    original_query=original_query,
                )
            ]
        final_plan["worker_tasks"] = normalized_tasks[: max(1, int(max_workers))]
        final_plan["worker_count"] = len(final_plan["worker_tasks"])
        final_plan["acceptance_criteria"] = _normalize_string_list(final_plan.get("acceptance_criteria") or [])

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
    final_plan["worker_count"] = min(final_plan.get("worker_count") or len(final_plan.get("worker_tasks") or []) or 1, max_workers)
    return final_plan


def _worker_reflection_prompt(
    *,
    task_id: str,
    worker_name: str,
    sub_query: str,
    allowed_tools: Sequence[str],
    done_condition: str,
    constraints: Sequence[str],
    memory_summary: str,
    evidence: Sequence[dict[str, Any]],
    reflection: dict[str, Any] | None = None,
    round_index: int,
    max_rounds: int,
) -> str:
    return f"""
You are a worker research agent inside a financial deep-research system.
You may ONLY use the allowed tools for this task.
You may NOT change the sub-query, broaden the scope, or use tools outside the allowed list.
You are not writing a report. Your job is to judge evidence sufficiency and decide whether another bounded research round is needed.

Task ID: {task_id}
Worker: {worker_name}
Sub-question: {sub_query}
Allowed tools: {json.dumps(list(allowed_tools), ensure_ascii=False)}
Done condition: {done_condition or "None"}
Constraints: {json.dumps(list(constraints), ensure_ascii=False)}
Current round: {round_index}/{max_rounds}

Task memory summary:
{memory_summary or "None"}

Evidence gathered so far:
{json.dumps(list(evidence), ensure_ascii=False)}

Reflection from prior step:
{json.dumps(reflection or {}, ensure_ascii=False)}

Decision rubric:
- Compare the evidence strictly against the done_condition, not against intuition.
- Prefer stopping only when the current evidence can directly answer the sub-query with traceable support.
- If evidence is thin, repetitive, outdated, low-confidence, or missing a key angle required by the done_condition, prefer retry.
- If the evidence comes from only one weak route when a stronger corroborating route is available in allowed_tools, prefer retry.
- If tools keep failing or the remaining gaps cannot realistically be closed within allowed_tools, return failed.
- If retrying, only reorganize tool order and research focus. Do not introduce new tools and do not rewrite the task.

What counts as a good retry plan:
- `next_tool_order` should start with the most promising allowed tool for the missing evidence.
- `next_focus` should name concrete missing aspects, not generic phrases like "more detail" or "better evidence".
- `constraint_violations` should mention only real violations of the given constraints.
- Keep `next_focus` short and search-ready: at most 3 items, each a concise phrase rather than a full sentence or long checklist.
- Keep `missing_aspects` short: at most 4 items, each naming one missing evidence angle.

Return STRICT JSON with keys:
- status: one of completed | needs_retry | failed
- sufficiency: float 0-1
- done_condition_met: boolean
- missing_aspects: list[str]
- constraint_violations: list[str]
- retry_recommended: boolean
- next_tool_order: list[str] (must be chosen from allowed tools only)
- next_focus: list[str]
- reasoning: string

Output rules:
- Return JSON only. No markdown.
- `completed` means the done_condition is met with the current evidence.
- `needs_retry` means another round inside allowed_tools is likely useful.
- `failed` means continuing is unlikely to materially improve the result.
"""


def _normalize_worker_reflection(raw_reflection: dict[str, Any], *, allowed_tools: Sequence[str]) -> dict[str, Any]:
    allowed = _normalize_tools(allowed_tools) or ["vector"]
    filtered_next_tool_order = [tool for tool in _normalize_tools(raw_reflection.get("next_tool_order") or allowed) if tool in allowed]
    done_condition_met = bool(raw_reflection.get("done_condition_met"))
    retry_recommended = bool(raw_reflection.get("retry_recommended"))
    status = str(raw_reflection.get("status") or "").strip().lower()
    if status not in {"completed", "needs_retry", "failed"}:
        if done_condition_met:
            status = "completed"
        elif retry_recommended:
            status = "needs_retry"
        else:
            status = "failed"
    try:
        sufficiency = float(raw_reflection.get("sufficiency") or 0.0)
    except Exception:
        sufficiency = 0.0
    return {
        "status": status,
        "sufficiency": max(0.0, min(1.0, sufficiency)),
        "done_condition_met": done_condition_met,
        "missing_aspects": _compact_retry_focus(raw_reflection.get("missing_aspects") or [], max_items=4, item_max_chars=96),
        "constraint_violations": _normalize_string_list(raw_reflection.get("constraint_violations") or []),
        "retry_recommended": retry_recommended,
        "next_tool_order": filtered_next_tool_order or list(allowed),
        "next_focus": _compact_retry_focus(raw_reflection.get("next_focus") or [], max_items=3, item_max_chars=72),
        "reasoning": str(raw_reflection.get("reasoning") or "").strip(),
    }


def _build_retry_query(
    sub_query: str,
    focus: Sequence[str] | None = None,
    *,
    tool_name: str | None = None,
) -> str:
    normalized_query = normalize_search_text(sub_query)
    focus_items = _compact_retry_focus(focus or [], max_items=3, item_max_chars=72)
    tool = str(tool_name or "").strip().lower()

    if tool in {"web", "crawler"}:
        return compact_search_query(
            normalized_query,
            focus=focus_items[:2],
            max_chars=400,
            max_focus_items=2,
            base_item_max_chars=180,
            focus_item_max_chars=72,
        )
    if tool == "fin_api":
        return compact_search_query(
            normalized_query,
            focus=focus_items[:1],
            max_chars=220,
            max_focus_items=1,
            base_item_max_chars=140,
            focus_item_max_chars=56,
        )
    if tool == "graph":
        return compact_search_query(
            normalized_query,
            focus=focus_items[:2],
            max_chars=420,
            max_focus_items=2,
            base_item_max_chars=180,
            focus_item_max_chars=72,
        )
    if not focus_items:
        return normalized_query
    return f"{normalized_query}\n补充关注点: {'；'.join(focus_items)}"


def _worker_status_from_reflection(reflection: dict[str, Any], *, evidence_payload: Sequence[dict[str, Any]], exhausted: bool) -> str:
    if reflection.get("done_condition_met") or reflection.get("status") == "completed":
        return "completed"
    if reflection.get("status") == "failed" and not evidence_payload:
        return "failed"
    if exhausted:
        return "failed" if not evidence_payload else "partial"
    return "partial" if evidence_payload else "failed"


def _truncate_text(text: Any, *, limit: int) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)].rstrip() + "…"


def _compact_worker_for_synthesis(result: dict[str, Any]) -> dict[str, Any]:
    reflection = result.get("reflection") if isinstance(result.get("reflection"), dict) else {}
    compact = result.get("compact") if isinstance(result.get("compact"), dict) else {}
    evidence_preview = []
    for evidence in (result.get("raw_evidence") or [])[:4]:
        if not isinstance(evidence, dict):
            continue
        preview = {
            "source": str(evidence.get("source") or "").strip(),
            "score": evidence.get("score"),
            "published_at": evidence.get("published_at"),
            "content_excerpt": _truncate_text(evidence.get("content"), limit=420),
        }
        artifacts = evidence.get("artifacts") if isinstance(evidence.get("artifacts"), list) else []
        if artifacts:
            preview["artifacts"] = [
                {
                    "title": str(artifact.get("title") or "").strip(),
                    "artifact_kind": str(artifact.get("artifact_kind") or "").strip(),
                    "media_type": str(artifact.get("media_type") or "").strip(),
                }
                for artifact in artifacts[:3]
                if isinstance(artifact, dict)
            ]
        evidence_preview.append(preview)
    return {
        "worker_name": result.get("worker_name"),
        "sub_query": result.get("sub_query"),
        "status": result.get("status"),
        "allowed_tools": result.get("allowed_tools") or [],
        "reflection": {
            "status": reflection.get("status"),
            "sufficiency": reflection.get("sufficiency"),
            "done_condition_met": reflection.get("done_condition_met"),
            "missing_aspects": (reflection.get("missing_aspects") or [])[:6],
            "constraint_violations": (reflection.get("constraint_violations") or [])[:4],
            "reasoning": _truncate_text(reflection.get("reasoning"), limit=280),
        },
        "compact": {
            "summary": _truncate_text(compact.get("summary"), limit=900),
            "confidence": compact.get("confidence"),
            "key_findings": (compact.get("key_findings") or [])[:6],
            "open_questions": (compact.get("open_questions") or [])[:6],
            "evidence_ids": (compact.get("evidence_ids") or [])[:12],
        },
        "evidence_preview": evidence_preview,
        "evidence_count": len(result.get("raw_evidence") or []),
    }


@langsmith_traceable(name="run_worker_task", run_type="chain")
async def run_worker_task(
    *,
    task_id: str,
    worker_name: str,
    sub_query: str,
    allowed_tools: Sequence[str],
    done_condition: str = "",
    constraints: Sequence[str] | None = None,
    llm: Any | None = None,
    memory_summary: str = "",
    max_tool_results_per_tool: int = 3,
    tool_timeout_seconds: float | None = None,
    max_reflection_rounds: int = 3,
) -> dict[str, Any]:
    worker_llm = llm or get_llm(temperature=0.0, max_retries=1)
    compact_llm = get_compact_llm()
    tools = _normalize_tools(allowed_tools) or ["vector"]
    constraints_list = _normalize_string_list(constraints or [])
    evidence: list[dict[str, Any]] = []
    reflection: dict[str, Any] = {
        "status": "failed",
        "sufficiency": 0.0,
        "done_condition_met": False,
        "missing_aspects": [],
        "constraint_violations": [],
        "retry_recommended": False,
        "next_tool_order": list(tools),
        "next_focus": [],
        "reasoning": "",
    }
    current_tool_order = _prioritize_tool_order(tools, allowed_tools=tools)
    current_focus: list[str] = []
    rounds_exhausted = False
    stalled_rounds = 0

    for round_index in range(1, max(1, int(max_reflection_rounds)) + 1):
        added_this_round = 0
        for tool in current_tool_order:
            context_evidence = _serialize_evidence(evidence) if tool == "python_sandbox" else None
            tool_kwargs: dict[str, Any] = {
                "limit": max_tool_results_per_tool,
                "timeout_seconds": tool_timeout_seconds,
            }
            if context_evidence is not None:
                tool_kwargs["context_evidence"] = context_evidence
            batch = await _execute_tool_with_timeout(
                tool,
                _build_retry_query(sub_query, current_focus, tool_name=tool),
                **tool_kwargs,
            )
            added_this_round += _merge_unique_evidence(evidence, batch)

        evidence_payload = _serialize_evidence(evidence)
        reflection_prompt = _worker_reflection_prompt(
            task_id=task_id,
            worker_name=worker_name,
            sub_query=sub_query,
            allowed_tools=tools,
            done_condition=done_condition,
            constraints=constraints_list,
            memory_summary=memory_summary,
            evidence=evidence_payload,
            reflection=reflection if round_index > 1 else None,
            round_index=round_index,
            max_rounds=max_reflection_rounds,
        )
        reflection_raw = worker_llm.invoke(reflection_prompt)
        parsed_reflection = reflection_raw if isinstance(reflection_raw, dict) else _jsonish_loads(_to_text(reflection_raw))
        reflection = _normalize_worker_reflection(parsed_reflection, allowed_tools=tools)
        if added_this_round == 0:
            stalled_rounds += 1
        else:
            stalled_rounds = 0
        if stalled_rounds >= 1 and round_index >= 2 and not reflection.get("done_condition_met"):
            existing_reasoning = str(reflection.get("reasoning") or "").strip()
            reflection = {
                **reflection,
                "status": "failed" if not evidence_payload else "needs_retry",
                "retry_recommended": False,
                "reasoning": (
                    f"{existing_reasoning} No new unique evidence was added in the latest round, so the worker is stopping early."
                    if existing_reasoning
                    else "No new unique evidence was added in the latest round, so the worker is stopping early."
                ),
            }

        should_stop = (
            reflection.get("done_condition_met")
            or reflection.get("status") == "completed"
            or reflection.get("status") == "failed"
            or not reflection.get("retry_recommended")
            or round_index >= max(1, int(max_reflection_rounds))
        )
        if should_stop:
            rounds_exhausted = round_index >= max(1, int(max_reflection_rounds)) and not (
                reflection.get("done_condition_met") or reflection.get("status") == "completed"
            )
            break
        current_tool_order = _prioritize_tool_order(reflection.get("next_tool_order") or tools, allowed_tools=tools)
        if _evidence_needs_crawler_followup(evidence_payload, allowed_tools=tools):
            current_tool_order = _prioritize_tool_order(["web", "crawler", *current_tool_order], allowed_tools=tools)
            if not current_focus:
                current_focus = [
                    "抓取候选网页正文，优先官方披露、投资者关系页面、财报、公告或一手报道",
                ]
                continue
        current_focus = list(reflection.get("next_focus") or [])

    evidence_payload = _serialize_evidence(evidence)
    compact = extract_worker_compact(
        worker_name=worker_name,
        sub_query=sub_query,
        done_condition=done_condition,
        constraints=constraints_list,
        allowed_tools=tools,
        raw_evidence=evidence_payload,
        reflection=reflection,
        llm=compact_llm,
    )
    compact.setdefault("summary", "")
    compact.setdefault("confidence", 0.0)
    compact.setdefault("open_questions", [])
    compact.setdefault("evidence_ids", [])
    compact.setdefault("key_findings", [])
    status = _worker_status_from_reflection(reflection, evidence_payload=evidence_payload, exhausted=rounds_exhausted)

    return {
        "worker_name": worker_name,
        "sub_query": sub_query,
        "status": status,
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
    worker_digest = [
        {
            "worker_name": result.get("worker_name"),
            "sub_query": result.get("sub_query"),
            "status": result.get("status"),
            "confidence": (result.get("compact") or {}).get("confidence"),
            "summary": _truncate_text((result.get("compact") or {}).get("summary"), limit=400),
            "key_findings": ((result.get("compact") or {}).get("key_findings") or [])[:5],
            "open_questions": ((result.get("compact") or {}).get("open_questions") or [])[:5],
            "evidence_ids": ((result.get("compact") or {}).get("evidence_ids") or [])[:10],
        }
        for result in worker_results or []
    ]
    compact_worker_outputs = [_compact_worker_for_synthesis(result) for result in worker_results or []]
    return f"""
You are the final synthesis agent for a financial deep-research task.
Use the worker outputs to write a rigorous markdown report that is evidence-grounded and uncertainty-aware.
Every factual claim must cite source ids from the worker outputs.

Original query:
{original_query}

Task memory summary:
{_truncate_text(memory_summary or "None", limit=1200)}

Worker digest:
{json.dumps(worker_digest, ensure_ascii=False, indent=2)}

Compacted worker outputs:
{json.dumps(compact_worker_outputs, ensure_ascii=False)}

Writing rules:
- Treat worker `completed` results as usable evidence.
- If a worker is partial or failed, do NOT turn its topic into a confident conclusion. Frame it as limited, provisional, or evidence-insufficient.
- If the available evidence does not support a requested dimension, explicitly say the evidence is insufficient instead of guessing.
- Do not use [Source ID: N/A], placeholder citations, or source ids not present in the worker outputs.
- Do not invent numbers, timelines, or causal claims that are not supported by evidence.
- Finance sections require actual supporting evidence. If the financial worker says evidence is insufficient, write that limitation plainly.
- Prefer a report structure that includes a dedicated limitations / unknowns section whenever any worker is partial or failed.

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

Please revise the report so:
- every non-trivial claim is cited with at least one known source id
- there are no placeholder citations such as [Source ID: N/A]
- there are no citations to unknown ids
- unsupported claims are removed or rewritten as limitations / unknowns
"""
    )
    return _to_text(raw).strip()


_CITATION_RE = re.compile(r"\[Source ID:\s*([^\]]+)\]")


def _report_has_invalid_citations(report: str, known_source_ids: set[str]) -> bool:
    text = str(report or "")
    if not text:
        return False
    seen_citation = False
    for match in _CITATION_RE.finditer(text):
        seen_citation = True
        source_id = str(match.group(1) or "").strip()
        if not source_id or source_id.upper() == "N/A":
            return True
        if known_source_ids and source_id not in known_source_ids:
            return True
    return bool(known_source_ids) and not seen_citation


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
    if _report_has_invalid_citations(report, known_source_ids):
        report = _repair_citations(synthesis_llm, report, known_source_ids)
    return report
