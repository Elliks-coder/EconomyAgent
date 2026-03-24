from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.llm import get_llm
from app.graph.state import AgentState
from app.research.agents import synthesize_task_report

WRITER_PROMPT = """You are an expert financial research analyst.
Your task is to synthesize the provided retrieved contexts into a comprehensive, well-structured research report responding to the original user query.

Original Query: {original_query}

Retrieved Contexts:
{contexts}

Instructions:
1. Write a detailed professional financial report in Markdown.
2. Structure the report logically with introductory, body, and conclusion sections using appropriate headers.
3. CRITICAL: You MUST ground every claim, fact, or metric with the source identifier provided in the contexts.
4. Use the exact citation format: [Source ID: <source_id_here>] immediately after the fact. Do NOT omit sources. If you use information from multiple sources for a single point, cite all of them: [Source ID: <id_1>][Source ID: <id_2>].
5. If the contexts are insufficient to fully answer the query, clearly state the limitations in a dedicated "Limitations & Unknowns" section at the end.
6. Do not hallucinate or add information not present in the contexts.

Your Financial Report:
"""


async def _legacy_write_report(state: AgentState) -> str:
    original_query = state.get("original_query", "")
    gathered_contexts = state.get("gathered_contexts", [])

    contexts_text = ""
    for ctx in gathered_contexts:
        contexts_text += f"---\nSource ID: {ctx.source}\n"
        if getattr(ctx, "published_at", None):
            contexts_text += f"Published At: {ctx.published_at}\n"
        contexts_text += f"Content: {ctx.content}\n"

    llm = get_llm()
    parser = StrOutputParser()

    prompt = ChatPromptTemplate.from_messages([
        ("system", WRITER_PROMPT),
    ])

    chain = prompt | llm | parser

    response = await chain.ainvoke(
        {
            "original_query": original_query,
            "contexts": contexts_text,
        }
    )
    return response


async def writer_node(state: AgentState) -> Dict[str, Any]:
    """
    Synthesizes the worker outputs into a final report.
    Falls back to the legacy context-based writer when worker results are absent.
    """
    original_query = str(state.get("original_query", "") or "").strip()
    worker_results = list(state.get("worker_results") or [])

    if worker_results:
        report = await synthesize_task_report(
            original_query=original_query,
            worker_results=worker_results,
            memory_summary=str(state.get("task_summary") or "").strip(),
        )
    else:
        report = await _legacy_write_report(state)

    return {"report_draft": report, "final_report": report}
