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
