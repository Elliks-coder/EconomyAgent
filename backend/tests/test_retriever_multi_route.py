import asyncio
import os
import importlib
import time

import pytest


@pytest.mark.asyncio
async def test_retriever_supports_vector_and_graph_routes():
    # Force local embeddings so vector route doesn't require external API.
    os.environ["EMBEDDINGS_MODE"] = "local"
    os.environ["LOCAL_EMBEDDINGS_DIM"] = "64"
    os.environ["DEMO_SEED"] = "true"

    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = "fin_deep_research_test_retriever"

    os.environ["NEO4J_URI"] = os.environ.get("NEO4J_URI", "bolt://localhost:7689")
    os.environ["NEO4J_USER"] = os.environ.get("NEO4J_USER", "neo4j")
    os.environ["NEO4J_PASSWORD"] = os.environ.get("NEO4J_PASSWORD", "economyagent")

    import app.core.config as config
    import app.tools.embeddings as embeddings
    import app.tools.vector_qdrant as vector_qdrant
    import app.tools.graph_neo4j as graph_neo4j
    import app.graph.nodes.retriever as retriever
    from app.graph.state import SubQuery

    # Reload to pick up env vars for this test.
    importlib.reload(config)
    importlib.reload(embeddings)
    importlib.reload(vector_qdrant)
    importlib.reload(graph_neo4j)
    importlib.reload(retriever)

    state = {
        "original_query": "demo",
        "sub_queries": [
            SubQuery(query="CATL battery supplier", tool_name="vector"),
            SubQuery(query="宁德时代", tool_name="graph"),
        ],
        "gathered_contexts": [],
        "report_draft": None,
        "current_iteration": 0,
        "messages": [],
    }

    out = await retriever.retriever_node(state)
    contexts = out.get("gathered_contexts") or []
    assert len(contexts) > 0

    sources = [c.source for c in contexts]
    assert any(str(s).startswith("qdrant:") for s in sources)
    assert any(str(s).startswith("graph:") for s in sources)


@pytest.mark.asyncio
async def test_retriever_auto_falls_back_to_vector_when_plan_has_no_vector():
    # When the planner doesn't explicitly ask for `vector`, we still want a
    # baseline internal-knowledge lookup to avoid returning only web/mock info.
    os.environ["EMBEDDINGS_MODE"] = "local"
    os.environ["LOCAL_EMBEDDINGS_DIM"] = "64"
    os.environ["DEMO_SEED"] = "true"

    os.environ["QDRANT_URL"] = os.environ.get("QDRANT_URL", "http://localhost:6335")
    os.environ["QDRANT_COLLECTION"] = "fin_deep_research_test_auto_vector"

    import app.core.config as config
    import app.tools.embeddings as embeddings
    import app.tools.vector_qdrant as vector_qdrant
    import app.graph.nodes.retriever as retriever

    importlib.reload(config)
    importlib.reload(embeddings)
    importlib.reload(vector_qdrant)
    importlib.reload(retriever)

    state = {
        "original_query": "CATL battery supplier",
        "sub_queries": [],
        "gathered_contexts": [],
        "report_draft": None,
        "current_iteration": 0,
        "messages": [],
    }

    out = await retriever.retriever_node(state)
    contexts = out.get("gathered_contexts") or []
    assert any(str(c.source).startswith("qdrant:") for c in contexts)


@pytest.mark.asyncio
async def test_legacy_retriever_times_out_slow_fin_api_tool(monkeypatch):
    import app.graph.nodes.retriever as retriever
    from app.graph.state import SubQuery

    async def fake_execute_tool(tool_name, query, *, limit=3):
        if tool_name == "vector":
            return [
                {
                    "content": f"vector evidence for {query}",
                    "source": "qdrant:fake-1",
                    "score": 0.9,
                    "published_at": "2026-03-17",
                }
            ]
        if tool_name == "fin_api":
            await asyncio.sleep(0.2)
            return [
                {
                    "content": f"slow fin evidence for {query}",
                    "source": "fin_api:GC=F",
                    "score": 0.9,
                    "published_at": "2026-03-17",
                }
            ]
        return []

    def fake_timeout(tool_name, override=None):
        if override is not None:
            return override
        return 0.01 if tool_name == "fin_api" else 15.0

    monkeypatch.setattr(retriever, "execute_tool", fake_execute_tool)
    monkeypatch.setattr(retriever, "_tool_timeout_seconds", fake_timeout)

    state = {
        "original_query": "黄金过去一年的走势",
        "sub_queries": [
            SubQuery(query="黄金过去一年的走势", tool_name="fin_api"),
            SubQuery(query="CATL battery supplier", tool_name="vector"),
        ],
        "gathered_contexts": [],
        "report_draft": None,
        "current_iteration": 0,
        "messages": [],
    }

    start = time.perf_counter()
    out = await retriever.retriever_node(state)
    elapsed = time.perf_counter() - start

    contexts = out.get("gathered_contexts") or []
    assert elapsed < 0.15
    assert any(str(c.source).startswith("qdrant:") for c in contexts)


@pytest.mark.asyncio
async def test_retriever_passes_worker_contract_fields_to_run_worker_task(monkeypatch):
    import app.graph.nodes.retriever as retriever

    captured = {}

    async def fake_run_worker_task(
        *,
        task_id,
        worker_name,
        sub_query,
        allowed_tools,
        done_condition="",
        constraints=None,
        memory_summary="",
        **kwargs,
    ):
        captured["task_id"] = task_id
        captured["worker_name"] = worker_name
        captured["sub_query"] = sub_query
        captured["allowed_tools"] = allowed_tools
        captured["done_condition"] = done_condition
        captured["constraints"] = list(constraints or [])
        captured["memory_summary"] = memory_summary
        return {
            "worker_name": worker_name,
            "sub_query": sub_query,
            "status": "completed",
            "allowed_tools": list(allowed_tools),
            "raw_evidence": [
                {
                    "source": "web:source-1",
                    "content": "evidence",
                    "score": 0.9,
                    "published_at": "2026-03-18",
                }
            ],
            "reflection": {"status": "completed", "done_condition_met": True},
            "compact": {
                "summary": "summary",
                "confidence": 0.8,
                "open_questions": [],
                "evidence_ids": ["web:source-1"],
                "key_findings": ["finding"],
            },
        }

    monkeypatch.setattr(retriever, "run_worker_task", fake_run_worker_task)

    state = {
        "task_id": "task_contract",
        "original_query": "分析比亚迪海外布局",
        "task_summary": "已有任务摘要",
        "manager_plan": {"worker_count": 1},
        "worker_tasks": [
            {
                "worker_name": "worker-overseas",
                "sub_query": "比亚迪海外市场推进情况",
                "allowed_tools": ["web", "vector"],
                "done_condition": "确认海外产能布局与主要市场进展。",
                "constraints": ["只使用允许工具", "优先2025年附近信息"],
            }
        ],
    }

    out = await retriever.retriever_node(state)

    assert captured["task_id"] == "task_contract"
    assert captured["worker_name"] == "worker-overseas"
    assert captured["allowed_tools"] == ["web", "vector"]
    assert captured["done_condition"] == "确认海外产能布局与主要市场进展。"
    assert captured["constraints"] == ["只使用允许工具", "优先2025年附近信息"]
    assert out["worker_results"][0]["worker_name"] == "worker-overseas"

