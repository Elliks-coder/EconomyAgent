import asyncio
import time
from dataclasses import dataclass

import pytest


@dataclass
class _FakeManagerLLM:
    calls: int = 0

    def invoke(self, payload):
        self.calls += 1
        if self.calls == 1:
            return {
                "plan": {
                "needs_revision": True,
                "worker_tasks": [
                    {
                        "worker_name": "worker-1",
                        "sub_query": "比亚迪电池布局",
                        "allowed_tools": ["vector", "web"],
                        "done_condition": "确认比亚迪电池路线与资本开支方向，并至少给出两个证据源。",
                        "constraints": ["只使用允许工具", "优先引用最新资料"],
                    }
                ],
            },
            "reflection": "拆解不够细",
        }
        return {
            "plan": {
                "needs_revision": False,
                "worker_tasks": [
                    {
                        "worker_name": "worker-1",
                        "sub_query": "比亚迪电池布局",
                        "allowed_tools": ["vector", "web"],
                        "done_condition": "确认比亚迪电池路线与资本开支方向，并至少给出两个证据源。",
                        "constraints": ["只使用允许工具", "优先引用最新资料"],
                    },
                    {
                        "worker_name": "worker-2",
                        "sub_query": "比亚迪海外市场",
                        "allowed_tools": ["web"],
                        "done_condition": "确认海外产能布局与主要市场进入进展。",
                        "constraints": ["聚焦2025年前后", "只保留可追溯结论"],
                    },
                ],
                "worker_count": 2,
            },
            "reflection": "OK",
        }


@pytest.mark.asyncio
async def test_manager_reflection_is_capped_at_three_rounds(monkeypatch):
    import app.research.agents as agents

    llm = _FakeManagerLLM()

    plan = await agents.plan_research_task(
        original_query="比亚迪2025年的战略布局是什么？",
        memory_summary="历史查询：比亚迪财报、海外市场",
        llm=llm,
        max_reflections=3,
    )

    assert llm.calls <= 3
    assert plan["worker_count"] == 2
    assert len(plan["worker_tasks"]) == 2
    assert plan["worker_tasks"][0]["worker_name"] == "worker-1"
    assert plan["worker_tasks"][0]["allowed_tools"] == ["vector", "web", "crawler"]
    assert "done_condition" in plan["worker_tasks"][0]
    assert plan["worker_tasks"][0]["constraints"] == ["只使用允许工具", "优先引用最新资料"]


@pytest.mark.asyncio
async def test_worker_returns_compact_result_after_reflection(monkeypatch):
    import app.research.agents as agents

    async def fake_execute_tool(tool_name, query, *, limit=3, timeout_seconds=None):
        return [
            {
                "content": f"{tool_name} evidence for {query}",
                "source": f"{tool_name}:source-1",
                "score": 0.9,
                "published_at": "2026-03-17",
            }
        ]

    class _FakeWorkerLLM:
        def invoke(self, payload):
            return {
                "status": "completed",
                "done_condition_met": True,
                "retry_recommended": False,
                "next_tool_order": ["vector", "web"],
                "next_focus": [],
                "missing_aspects": [],
                "constraint_violations": [],
                "reasoning": "证据已经满足完成条件。",
            }

    def fake_compact(*, worker_name, sub_query, done_condition, constraints, allowed_tools, raw_evidence, reflection, llm=None):
        return {
            "summary": "比亚迪在电池和海外市场同时推进。",
            "confidence": 0.82,
            "open_questions": ["海外工厂产能的时间表"],
            "evidence_ids": ["vector:source-1", "web:source-1"],
            "key_findings": ["刀片电池与海外布局并行推进"],
        }

    monkeypatch.setattr(agents, "_execute_tool_with_timeout", fake_execute_tool)
    monkeypatch.setattr(agents, "extract_worker_compact", fake_compact)

    result = await agents.run_worker_task(
        task_id="task_x",
        worker_name="worker-1",
        sub_query="比亚迪电池布局",
        allowed_tools=["vector", "web"],
        done_condition="确认电池路线与海外市场推进，并给出至少两个证据源。",
        constraints=["只使用允许工具", "优先最新证据"],
        llm=_FakeWorkerLLM(),
    )

    assert result["worker_name"] == "worker-1"
    assert result["status"] == "completed"
    assert result["compact"]["confidence"] >= 0.8
    assert result["compact"]["open_questions"]
    assert result["raw_evidence"]


@pytest.mark.asyncio
async def test_worker_retries_within_allowed_tools_until_done(monkeypatch):
    import app.research.agents as agents

    tool_calls = []
    llm_calls = []

    async def fake_execute_tool(tool_name, query, *, limit=3, timeout_seconds=None):
        tool_calls.append((tool_name, query))
        if len(tool_calls) == 1:
            return [
                {
                    "content": "vector evidence round 1",
                    "source": "vector:source-1",
                    "score": 0.5,
                    "published_at": "2026-03-17",
                }
            ]
        return [
            {
                "content": "web evidence round 2",
                "source": "web:source-2",
                "score": 0.91,
                "published_at": "2026-03-18",
            }
        ]

    class _RetryWorkerLLM:
        def invoke(self, payload):
            llm_calls.append(payload)
            if len(llm_calls) == 1:
                return {
                    "status": "needs_retry",
                    "done_condition_met": False,
                    "retry_recommended": True,
                    "next_tool_order": ["web", "vector", "fin_api"],
                    "next_focus": ["补充最新市场资料"],
                    "missing_aspects": ["缺少最新外部验证"],
                    "constraint_violations": [],
                    "reasoning": "当前只拿到单一路径证据，需要补充最新外部验证。",
                }
            return {
                "status": "completed",
                "done_condition_met": True,
                "retry_recommended": False,
                "next_tool_order": ["web", "vector"],
                "next_focus": [],
                "missing_aspects": [],
                "constraint_violations": [],
                "reasoning": "证据已经充分。",
            }

    def fake_compact(*, worker_name, sub_query, done_condition, constraints, allowed_tools, raw_evidence, reflection, llm=None):
        return {
            "summary": "已补齐最新验证证据。",
            "confidence": 0.88,
            "open_questions": [],
            "evidence_ids": [item["source"] for item in raw_evidence],
            "key_findings": ["最新外部验证已补齐"],
        }

    monkeypatch.setattr(agents, "_execute_tool_with_timeout", fake_execute_tool)
    monkeypatch.setattr(agents, "extract_worker_compact", fake_compact)

    result = await agents.run_worker_task(
        task_id="task_retry",
        worker_name="worker-retry",
        sub_query="比亚迪海外市场",
        allowed_tools=["vector", "web"],
        done_condition="至少拿到内部知识和最新外部验证两个来源。",
        constraints=["只使用允许工具"],
        llm=_RetryWorkerLLM(),
    )

    assert result["status"] == "completed"
    assert len(llm_calls) == 2
    assert [call[0] for call in tool_calls] == ["vector", "web", "web", "vector"]
    assert all(tool in {"vector", "web"} for tool, _ in tool_calls)
    assert any("补充最新市场资料" in query for _, query in tool_calls[1:])
    assert result["compact"]["evidence_ids"] == ["vector:source-1", "web:source-2"]


@pytest.mark.asyncio
async def test_worker_uses_dedicated_compact_model(monkeypatch):
    import app.research.agents as agents

    async def fake_execute_tool(tool_name, query, *, limit=3, timeout_seconds=None):
        return [
            {
                "content": "evidence",
                "source": f"{tool_name}:source-1",
                "score": 0.9,
                "published_at": "2026-03-17",
            }
        ]

    captured = {}

    class _FakeWorkerLLM:
        def invoke(self, payload):
            return {
                "status": "completed",
                "done_condition_met": True,
                "retry_recommended": False,
                "next_tool_order": ["vector"],
                "next_focus": [],
                "missing_aspects": [],
                "constraint_violations": [],
                "reasoning": "已完成。",
            }

    class _FakeCompactLLM:
        pass

    def fake_compact(*, worker_name, sub_query, done_condition, constraints, allowed_tools, raw_evidence, reflection, llm=None):
        captured["llm"] = llm
        return {
            "summary": "summary",
            "confidence": 0.7,
            "open_questions": [],
            "evidence_ids": ["vector:source-1"],
            "key_findings": ["finding"],
        }

    compact_llm = _FakeCompactLLM()
    monkeypatch.setattr(agents, "_execute_tool_with_timeout", fake_execute_tool)
    monkeypatch.setattr(agents, "extract_worker_compact", fake_compact)
    monkeypatch.setattr(agents, "get_compact_llm", lambda: compact_llm)

    worker_llm = _FakeWorkerLLM()
    await agents.run_worker_task(
        task_id="task_compact",
        worker_name="worker-compact",
        sub_query="宁德时代电池路线",
        allowed_tools=["vector"],
        done_condition="拿到一条可用证据即可。",
        constraints=["只使用允许工具"],
        llm=worker_llm,
    )

    assert captured["llm"] is compact_llm


@pytest.mark.asyncio
async def test_worker_passes_prior_evidence_into_python_sandbox(monkeypatch):
    import app.research.agents as agents

    sandbox_contexts = []

    async def fake_execute_tool(tool_name, query, *, limit=3, timeout_seconds=None, context_evidence=None):
        if tool_name == "fin_api":
            return [
                {
                    "content": "Revenue 777B; net profit 40B",
                    "source": "fin_api:BYD",
                    "score": 0.9,
                    "published_at": "2026-03-18",
                }
            ]
        if tool_name == "python_sandbox":
            sandbox_contexts.append(list(context_evidence or []))
            return [
                {
                    "content": "DCF fair value 123.4; chart saved.",
                    "source": "python_sandbox:run-1",
                    "score": 0.88,
                    "published_at": None,
                }
            ]
        return []

    class _FakeWorkerLLM:
        def invoke(self, payload):
            return {
                "status": "completed",
                "done_condition_met": True,
                "retry_recommended": False,
                "next_tool_order": ["fin_api", "python_sandbox"],
                "next_focus": [],
                "missing_aspects": [],
                "constraint_violations": [],
                "reasoning": "证据已经充分。",
            }

    def fake_compact(*, worker_name, sub_query, done_condition, constraints, allowed_tools, raw_evidence, reflection, llm=None):
        return {
            "summary": "已完成财务建模。",
            "confidence": 0.9,
            "open_questions": [],
            "evidence_ids": [item["source"] for item in raw_evidence],
            "key_findings": ["DCF fair value 123.4"],
        }

    monkeypatch.setattr(agents, "_execute_tool_with_timeout", fake_execute_tool)
    monkeypatch.setattr(agents, "extract_worker_compact", fake_compact)
    monkeypatch.setattr(agents, "get_compact_llm", lambda: object())

    result = await agents.run_worker_task(
        task_id="task_sandbox",
        worker_name="worker-sandbox",
        sub_query="基于财务数据做一个简单DCF。",
        allowed_tools=["fin_api", "python_sandbox"],
        done_condition="至少拿到一条财务数据并完成一个简单估值模型。",
        constraints=["先取数再建模"],
        llm=_FakeWorkerLLM(),
    )

    assert result["status"] == "completed"
    assert sandbox_contexts
    assert sandbox_contexts[0][0]["source"] == "fin_api:BYD"
    assert any(item["source"] == "python_sandbox:run-1" for item in result["raw_evidence"])


@pytest.mark.asyncio
async def test_worker_can_use_crawler_tool(monkeypatch):
    import app.research.agents as agents

    async def fake_execute_tool(tool_name, query, *, limit=3, timeout_seconds=None, context_evidence=None):
        if tool_name == "crawler":
            return [
                {
                    "content": "BYD is accelerating overseas expansion in Europe and South America.",
                    "source": "https://example.com/byd-crawl",
                    "score": 0.91,
                    "published_at": "2026-03-18",
                }
            ]
        return []

    class _FakeWorkerLLM:
        def invoke(self, payload):
            return {
                "status": "completed",
                "done_condition_met": True,
                "retry_recommended": False,
                "next_tool_order": ["crawler"],
                "next_focus": [],
                "missing_aspects": [],
                "constraint_violations": [],
                "reasoning": "抓取正文后证据已经足够。",
            }

    def fake_compact(*, worker_name, sub_query, done_condition, constraints, allowed_tools, raw_evidence, reflection, llm=None):
        return {
            "summary": "已抓取到网页正文。",
            "confidence": 0.86,
            "open_questions": [],
            "evidence_ids": [item["source"] for item in raw_evidence],
            "key_findings": ["海外扩张方向已在正文中确认"],
        }

    monkeypatch.setattr(agents, "_execute_tool_with_timeout", fake_execute_tool)
    monkeypatch.setattr(agents, "extract_worker_compact", fake_compact)
    monkeypatch.setattr(agents, "get_compact_llm", lambda: object())

    result = await agents.run_worker_task(
        task_id="task_crawler",
        worker_name="worker-crawler",
        sub_query="研究比亚迪海外扩张的网页正文证据。",
        allowed_tools=["crawler"],
        done_condition="至少抓取到一条与比亚迪海外扩张相关的网页正文。",
        constraints=["优先抓取正文"],
        llm=_FakeWorkerLLM(),
    )

    assert result["status"] == "completed"
    assert result["raw_evidence"][0]["source"] == "https://example.com/byd-crawl"
    assert result["compact"]["evidence_ids"] == ["https://example.com/byd-crawl"]


@pytest.mark.asyncio
async def test_synthesis_repairs_na_and_unknown_citations():
    import app.research.agents as agents

    class _FakeSynthesisLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, payload):
            self.calls += 1
            if self.calls == 1:
                return "# 报告\n\n财务表现稳健。[Source ID: N/A]\n\n海外扩张顺利。[Source ID: unknown:1]"
            return "# 报告\n\n财务数据证据不足，暂不下结论。\n\n海外扩张已有阶段性进展。[Source ID: web:source-1]"

    report = await agents.synthesize_task_report(
        original_query="分析比亚迪海外扩张",
        memory_summary="",
        worker_results=[
            {
                "worker_name": "worker-1",
                "sub_query": "海外扩张",
                "status": "partial",
                "allowed_tools": ["web"],
                "raw_evidence": [
                    {
                        "source": "web:source-1",
                        "content": "比亚迪海外扩张 evidence",
                        "score": 0.9,
                        "published_at": "2026-03-18",
                    }
                ],
                "reflection": {"status": "partial"},
                "compact": {
                    "summary": "海外扩张已有阶段性进展，但财务证据不足。",
                    "confidence": 0.4,
                    "open_questions": ["缺少财务硬数据"],
                    "evidence_ids": ["web:source-1"],
                    "key_findings": ["海外扩张已有阶段性进展"],
                },
            }
        ],
        llm=_FakeSynthesisLLM(),
    )

    assert "[Source ID: N/A]" not in report
    assert "unknown:1" not in report
    assert "[Source ID: web:source-1]" in report


def test_synthesis_prompt_requires_caution_for_partial_workers():
    import app.research.agents as agents

    prompt = agents._synthesis_prompt(
        original_query="分析比亚迪2025年战略布局",
        memory_summary="已有任务摘要",
        worker_results=[
            {
                "worker_name": "worker-1",
                "sub_query": "财务与盈利能力",
                "status": "partial",
                "allowed_tools": ["fin_api", "vector"],
                "raw_evidence": [],
                "reflection": {"status": "needs_retry"},
                "compact": {
                    "summary": "财务证据不足。",
                    "confidence": 0.2,
                    "open_questions": ["缺少收入趋势"],
                    "evidence_ids": [],
                    "key_findings": [],
                },
            }
        ],
    )

    assert "partial" in prompt
    assert "Do not use [Source ID: N/A]" in prompt
    assert "If a worker is partial or failed" in prompt


@pytest.mark.asyncio
async def test_worker_times_out_slow_fin_api_tool(monkeypatch):
    import app.research.agents as agents

    def slow_fin_info(query):
        time.sleep(0.2)
        return {
            "symbol": "GC=F",
            "resolved_symbol": "GC=F",
            "asset_type": "commodity",
            "shortName": "黄金",
            "currentPrice": 2031.5,
            "trend_summary": "黄金走势平稳",
            "summary": "黄金走势平稳",
        }

    class _FakeWorkerLLM:
        def invoke(self, payload):
            return {
                "status": "failed",
                "done_condition_met": False,
                "retry_recommended": False,
                "next_tool_order": ["fin_api"],
                "next_focus": [],
                "missing_aspects": ["金融数据未返回"],
                "constraint_violations": [],
                "reasoning": "金融数据未返回。",
            }

    def fake_compact(*, worker_name, sub_query, done_condition, constraints, allowed_tools, raw_evidence, reflection, llm=None):
        return {
            "summary": "金融工具应当能超时返回。",
            "confidence": 0.5,
            "open_questions": ["需要补充其他市场数据源"],
            "evidence_ids": [],
            "key_findings": [],
        }

    monkeypatch.setattr(agents, "get_combined_fin_info", slow_fin_info)
    monkeypatch.setattr(agents, "extract_worker_compact", fake_compact)
    monkeypatch.setattr(agents, "get_compact_llm", lambda: object())

    start = time.perf_counter()
    result = await agents.run_worker_task(
        task_id="task_timeout",
        worker_name="worker-timeout",
        sub_query="黄金过去一年的走势",
        allowed_tools=["fin_api"],
        done_condition="拿到至少一条金融市场数据。",
        constraints=["只使用允许工具"],
        llm=_FakeWorkerLLM(),
        tool_timeout_seconds=0.01,
    )
    elapsed = time.perf_counter() - start

    assert elapsed < 0.15
    assert result["status"] == "failed"
    assert result["raw_evidence"] == []


@pytest.mark.asyncio
async def test_outer_tool_timeout_is_disabled_by_default(monkeypatch):
    import app.research.agents as agents

    recorded = {"wait_for_calls": 0}

    async def fake_execute_tool(tool_name, query, *, limit=3):
        return [{"content": f"{tool_name} evidence", "source": f"{tool_name}:1", "score": 0.9}]

    async def fake_wait_for(coro, timeout):
        recorded["wait_for_calls"] += 1
        return await coro

    monkeypatch.setattr(agents, "execute_tool", fake_execute_tool)
    monkeypatch.setattr(agents.asyncio, "wait_for", fake_wait_for)
    monkeypatch.setattr(agents, "_tool_timeout_seconds", lambda tool_name, override=None: None)

    vector_result = await agents._execute_tool_with_timeout("vector", "query")
    web_result = await agents._execute_tool_with_timeout("web", "query")

    assert recorded["wait_for_calls"] == 0
    assert vector_result[0]["source"] == "vector:1"
    assert web_result[0]["source"] == "web:1"


def test_execute_tool_fin_api_returns_empty_for_empty_result(monkeypatch):
    import app.research.agents as agents

    monkeypatch.setattr(agents, "get_combined_fin_info", lambda query: {})

    result = asyncio.run(agents.execute_tool("fin_api", "AI芯片市场竞争"))

    assert result == []


def test_manager_can_load_memory_bundle_directly(monkeypatch):
    import importlib
    import os
    import uuid

    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )

    import app.core.config as config
    import app.research.memory as memory
    import app.research.store as store

    importlib.reload(config)
    importlib.reload(store)
    importlib.reload(memory)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    store.upsert_working_memory_snapshot(
        task_id=task_id,
        snapshot={
            "current_goal": "分析比亚迪",
            "constraints": ["只看A股公告"],
            "current_plan": {"worker_count": 1},
            "recent_errors": [],
            "recent_turns": [{"role": "user", "content": "请分析比亚迪"}],
            "last_manager_compact": {"task_goal": "分析比亚迪"},
        },
    )
    store.upsert_task_memory_state(
        task_id=task_id,
        state={
            "global_goal": "分析比亚迪",
            "global_plan": ["先公告后财报"],
            "current_progress": ["任务初始化"],
            "known_facts": ["比亚迪是A股公司"],
            "open_questions": ["海外布局"],
        },
    )

    monkeypatch.setattr(
        memory,
        "recall_episodic_memory",
        lambda query, *, limit=3: [{"source": "episodic:1", "content": query, "score": 0.9}],
    )
    monkeypatch.setattr(
        memory,
        "recall_semantic_memory",
        lambda query, *, limit=3: [{"source": "semantic:1", "content": query, "score": 0.8}],
    )

    bundle = memory.load_manager_memory_bundle(
        task_id=task_id,
        query="比亚迪2025年战略",
        include_episodic=True,
        include_semantic=True,
    )

    assert bundle["working_memory"]["current_goal"] == "分析比亚迪"
    assert bundle["task_memory"]["global_goal"] == "分析比亚迪"
    assert bundle["episodic_memory"][0]["source"] == "episodic:1"
    assert bundle["semantic_memory"][0]["source"] == "semantic:1"
    assert "current_goal" in bundle["summary"]


def test_build_retry_query_compacts_search_tools():
    import app.research.agents as agents

    query = (
        "识别并对比宁德时代与比亚迪2025年面临的主要风险，包括地缘政治风险、供应链风险、技术风险、竞争风险、监管风险。"
    )
    focus = [
        "搜索宁德时代2024年年报风险因素章节，关键词：宁德时代 年报 风险因素 风险提示",
        "搜索比亚迪2024年年报风险因素章节，关键词：比亚迪 年报 风险因素 风险提示",
        "搜索两家公司地缘政治和关税相关新闻，关键词：CATL BYD 关税 制裁 美国 欧洲",
        "这条不应该再被拼进检索 query，因为前三条已经够了",
    ]

    retry_query = agents._build_retry_query(query, focus, tool_name="web")

    assert len(retry_query) <= 400
    assert "补充关注点" not in retry_query
    assert retry_query.count("；") <= 4


def test_build_retry_query_keeps_fin_api_short():
    import app.research.agents as agents

    retry_query = agents._build_retry_query(
        "比亚迪2025年的财务与盈利能力支撑情况如何？分析至少两个支持因素并生成趋势图。",
        [
            "优先确认收入、净利润和利润率趋势",
            "补充关注点：如果能拿到结构化数据再考虑绘图",
        ],
        tool_name="fin_api",
    )

    assert len(retry_query) <= 220
    assert "补充关注点" not in retry_query
