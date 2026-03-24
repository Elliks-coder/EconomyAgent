import importlib
import os
import uuid

import pytest


def test_persist_task_memory_artifacts_saves_worker_and_report_memory(monkeypatch):
    import app.research.memory as memory

    captured = {"episodic": [], "semantic": []}

    def fake_store_episodic_memory(**kwargs):
        captured["episodic"].append(kwargs)
        return [f"episodic-{len(captured['episodic'])}"]

    def fake_store_semantic_memory(**kwargs):
        captured["semantic"].append(kwargs)
        return f"semantic-{len(captured['semantic'])}"

    monkeypatch.setattr(memory, "store_episodic_memory", fake_store_episodic_memory)
    monkeypatch.setattr(memory, "store_semantic_memory", fake_store_semantic_memory)

    worker_results = [
        {
            "worker_name": "worker-1",
            "sub_query": "请分析比亚迪2025年的战略布局",
            "allowed_tools": ["vector", "web"],
            "reflection": {"summary": "证据足够"},
            "compact": {
                "summary": "比亚迪继续推进电动化和海外布局。",
                "confidence": 0.91,
                "open_questions": ["海外产能节奏"],
                "evidence_ids": ["qdrant:dense:1"],
                "key_findings": ["比亚迪在电池和整车协同上持续推进。"],
            },
            "raw_evidence": [
                {
                    "source": "qdrant:dense:1",
                    "content": "公告 evidence",
                    "score": 0.95,
                    "published_at": "2026-03-17",
                }
            ],
            "status": "completed",
        }
    ]

    result = memory.persist_task_memory_artifacts(
        task_id="task_memory_sink_1",
        query="请分析比亚迪2025年的战略布局",
        worker_results=worker_results,
        report="# Final Report\n\n比亚迪持续推进电动化。",
        session_id="session_1",
    )

    assert result["episodic_saved"] == 2
    assert result["semantic_saved"] >= 2
    assert captured["episodic"][0]["title"] == "worker-1 worklog"
    assert captured["episodic"][-1]["title"] == "final report"
    assert "002594" in captured["episodic"][0]["company_nodes"]
    assert captured["semantic"][0]["relation"] == "HAS_RESEARCH_FACT"
    assert any(item["subject"] for item in captured["semantic"])


@pytest.mark.asyncio
async def test_run_research_task_sinks_memory_after_final_report(tmp_path, monkeypatch):
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )
    os.environ["RESEARCH_ARTIFACTS_DIR"] = str(tmp_path)

    import app.core.config as config
    import app.research.artifacts as artifacts
    import app.research.memory as memory
    import app.research.service as service
    import app.research.store as store

    importlib.reload(config)
    importlib.reload(store)
    importlib.reload(artifacts)
    importlib.reload(memory)
    importlib.reload(service)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    captured = {}

    def fake_persist_task_memory_artifacts(**kwargs):
        captured["sink"] = kwargs
        return {
            "episodic_saved": 1,
            "semantic_saved": 1,
            "episodic_ids": ["episodic-1"],
            "semantic_keys": ["semantic-1"],
            "semantic_facts": ["比亚迪持续推进电动化。"],
        }

    class FakeGraph:
        async def astream(self, initial_state, config=None):
            yield {
                "planner": {
                    "manager_plan": {"worker_count": 1},
                    "sub_queries": [],
                    "worker_tasks": [],
                    "manager_reflection_count": 1,
                }
            }
            yield {
                "retriever": {
                    "worker_results": [
                        {
                            "worker_name": "worker-1",
                            "sub_query": "请分析比亚迪2025年的战略布局",
                            "allowed_tools": ["vector"],
                            "reflection": {"summary": "证据足够"},
                            "compact": {
                                "summary": "比亚迪持续推进电动化。",
                                "confidence": 0.88,
                                "open_questions": [],
                                "evidence_ids": ["vector:source-1"],
                                "key_findings": ["比亚迪在动力电池和整车协同上继续加码。"],
                            },
                            "raw_evidence": [
                                {
                                    "source": "vector:source-1",
                                    "content": "公告 evidence",
                                    "score": 0.95,
                                    "published_at": "2026-03-17",
                                }
                            ],
                            "status": "completed",
                        }
                    ]
                }
            }
            yield {
                "writer": {
                    "report_draft": "# Report\n\n- finding\n",
                    "final_report": "# Report\n\n- finding\n",
                }
            }

    monkeypatch.setattr(memory, "persist_task_memory_artifacts", fake_persist_task_memory_artifacts)
    monkeypatch.setattr(service, "app_graph", FakeGraph())

    result = await service.run_research_task(task_id=task_id, query="请分析比亚迪2025年的战略布局", persist_history=True)

    assert result["final_report"].strip() == "# Report\n\n- finding"
    assert captured["sink"]["task_id"] == task_id
    assert captured["sink"]["report"].strip() == "# Report\n\n- finding"
