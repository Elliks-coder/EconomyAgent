import importlib
import os
import uuid

import pytest


def test_markdown_artifact_metadata_is_persisted(tmp_path):
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )
    os.environ["RESEARCH_ARTIFACTS_DIR"] = str(tmp_path)

    import app.core.config as config
    import app.research.store as store
    import app.research.artifacts as artifacts

    importlib.reload(config)
    importlib.reload(store)
    importlib.reload(artifacts)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    session_id = store.create_session(task_id=task_id, title="Artifact task")

    record = artifacts.write_markdown_artifact(
        task_id=task_id,
        session_id=session_id,
        artifact_type="worker_worklog_md",
        title="worker-1 worklog",
        markdown_content="# Worklog\n\n- finding one\n- finding two",
        json_content={"summary": "finding one"},
        evidence_refs=["vector:source-1"],
    )

    assert record["task_id"] == task_id
    assert record["artifact_type"] == "worker_worklog_md"
    assert os.path.exists(record["artifact_path"])
    assert "# Worklog" in open(record["artifact_path"], encoding="utf-8").read()

    artifacts_rows = store.list_artifacts(task_id)
    assert len(artifacts_rows) == 1
    assert artifacts_rows[0]["artifact_type"] == "worker_worklog_md"
    assert artifacts_rows[0]["artifact_path"] == record["artifact_path"]


@pytest.mark.asyncio
async def test_run_research_task_writes_markdown_artifacts_and_keeps_report_shape(tmp_path, monkeypatch):
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )
    os.environ["RESEARCH_ARTIFACTS_DIR"] = str(tmp_path)

    import app.core.config as config
    import app.research.artifacts as artifacts
    import app.research.service as service
    import app.research.store as store

    importlib.reload(config)
    importlib.reload(store)
    importlib.reload(artifacts)
    importlib.reload(service)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(
        service.research_memory,
        "persist_task_memory_artifacts",
        lambda **kwargs: {
            "episodic_saved": 0,
            "semantic_saved": 0,
            "episodic_ids": [],
            "semantic_keys": [],
            "semantic_facts": [],
        },
    )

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
                            "sub_query": "比亚迪战略",
                            "allowed_tools": ["vector"],
                            "reflection": {"summary": "先看公告"},
                            "compact": {
                                "summary": "比亚迪继续推进电动化",
                                "confidence": 0.88,
                                "open_questions": ["海外布局"],
                                "evidence_ids": ["vector:source-1"],
                                "key_findings": ["持续推进电动化"],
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

    monkeypatch.setattr(service, "app_graph", FakeGraph())

    result = await service.run_research_task(task_id=task_id, query="比亚迪战略", persist_history=True)
    detail = service.get_history_task(task_id)
    artifacts_rows = store.list_artifacts(task_id)

    assert result["final_report"].strip() == "# Report\n\n- finding"
    assert detail["task"]["final_report"].strip() == "# Report\n\n- finding"
    assert any(row["artifact_type"] == "worker_worklog_md" for row in artifacts_rows)
    assert any(row["artifact_type"] == "final_report_md" for row in artifacts_rows)
