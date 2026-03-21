import asyncio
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
                            "name": "worker-1",
                            "sub_query": "比亚迪电池布局",
                            "tools": ["vector", "web"],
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
                        "name": "worker-1",
                        "sub_query": "比亚迪电池布局",
                        "tools": ["vector", "web"],
                    },
                    {
                        "name": "worker-2",
                        "sub_query": "比亚迪海外市场",
                        "tools": ["web"],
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
    assert plan["worker_tasks"][0]["tools"] == ["vector", "web"]


@pytest.mark.asyncio
async def test_worker_returns_compact_result_after_reflection(monkeypatch):
    import app.research.agents as agents

    async def fake_execute_tool(tool_name, query, *, limit=3):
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
                "summary": "比亚迪在电池和海外市场同时推进。",
                "confidence": 0.82,
                "open_questions": ["海外工厂产能的时间表"],
                "evidence_ids": ["vector:source-1", "web:source-1"],
            }

    monkeypatch.setattr(agents, "execute_tool", fake_execute_tool)

    result = await agents.run_worker_task(
        task_id="task_x",
        worker_name="worker-1",
        sub_query="比亚迪电池布局",
        allowed_tools=["vector", "web"],
        llm=_FakeWorkerLLM(),
    )

    assert result["worker_name"] == "worker-1"
    assert result["status"] == "completed"
    assert result["compact"]["confidence"] >= 0.8
    assert result["compact"]["open_questions"]
    assert result["raw_evidence"]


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
