from __future__ import annotations

import asyncio

import pytest


@pytest.mark.asyncio
async def test_retriever_returns_failed_worker_result_when_worker_times_out(monkeypatch):
    import app.graph.nodes.retriever as retriever

    async def slow_run_worker_task(**kwargs):
        await asyncio.sleep(0.2)
        return {
            "worker_name": kwargs["worker_name"],
            "sub_query": kwargs["sub_query"],
            "status": "completed",
            "allowed_tools": list(kwargs["allowed_tools"]),
            "raw_evidence": [],
            "reflection": {},
            "compact": {
                "summary": "summary",
                "confidence": 0.9,
                "open_questions": [],
                "evidence_ids": [],
                "key_findings": [],
            },
        }

    monkeypatch.setattr(retriever, "run_worker_task", slow_run_worker_task)
    monkeypatch.setattr(retriever.settings, "WORKER_EXECUTION_TIMEOUT_SECONDS", 0.01)

    state = {
        "task_id": "task_timeout_guard",
        "original_query": "Analyze BYD 2025 strategy",
        "task_summary": "",
        "manager_plan": {"worker_count": 1},
        "worker_tasks": [
            {
                "worker_name": "slow-worker",
                "sub_query": "Analyze BYD's 2025 financial guidance.",
                "allowed_tools": ["web", "crawler"],
                "done_condition": "Find at least one primary source.",
                "constraints": ["Prioritize official disclosures"],
            }
        ],
    }

    out = await retriever.retriever_node(state)

    assert out["worker_results"][0]["worker_name"] == "slow-worker"
    assert out["worker_results"][0]["status"] == "failed"
    assert "stopped to keep the overall report responsive" in out["worker_results"][0]["compact"]["summary"]
