from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_manager_adds_crawler_when_web_is_allowed():
    import app.research.agents as agents

    class _FakeManagerLLM:
        def invoke(self, payload):
            return {
                "plan": {
                    "needs_revision": False,
                    "worker_tasks": [
                        {
                            "worker_name": "strategy_worker",
                            "sub_query": "Analyze BYD's 2025 overseas strategy and competitive positioning.",
                            "allowed_tools": ["web", "vector"],
                            "done_condition": "Confirm at least two strategy moves for 2025 with evidence.",
                            "constraints": ["Prioritize 2025 sources", "Stay within BYD"],
                        }
                    ],
                }
            }

    plan = await agents.plan_research_task(
        original_query="Analyze BYD's 2025 strategic positioning.",
        memory_summary="",
        llm=_FakeManagerLLM(),
    )

    assert plan["worker_tasks"][0]["allowed_tools"] == ["web", "crawler", "vector"]


@pytest.mark.asyncio
async def test_worker_preserves_python_sandbox_artifact_metadata(monkeypatch, tmp_path):
    import app.research.agents as agents

    chart_path = tmp_path / "profit-bridge.png"
    chart_path.write_bytes(b"png")

    async def fake_execute_tool(tool_name, query, *, limit=3, timeout_seconds=None, context_evidence=None):
        if tool_name == "python_sandbox":
            return [
                {
                    "content": "Sandbox finished and saved a bridge chart.",
                    "source": "python_sandbox:run-1",
                    "score": 0.91,
                    "published_at": None,
                    "artifacts": [
                        {
                            "path": str(chart_path),
                            "title": "Profit Bridge",
                            "media_type": "image/png",
                            "artifact_kind": "chart",
                        }
                    ],
                }
            ]
        return []

    class _FakeWorkerLLM:
        def invoke(self, payload):
            return {
                "status": "completed",
                "done_condition_met": True,
                "retry_recommended": False,
                "next_tool_order": ["python_sandbox"],
                "next_focus": [],
                "missing_aspects": [],
                "constraint_violations": [],
                "reasoning": "The modeling output and chart satisfy the task.",
            }

    def fake_compact(*, worker_name, sub_query, done_condition, constraints, allowed_tools, raw_evidence, reflection, llm=None):
        return {
            "summary": "A chart-backed sandbox run completed.",
            "confidence": 0.9,
            "open_questions": [],
            "evidence_ids": [item["source"] for item in raw_evidence],
            "key_findings": ["Profit bridge chart created"],
        }

    monkeypatch.setattr(agents, "_execute_tool_with_timeout", fake_execute_tool)
    monkeypatch.setattr(agents, "extract_worker_compact", fake_compact)
    monkeypatch.setattr(agents, "get_compact_llm", lambda: object())

    result = await agents.run_worker_task(
        task_id="task-artifacts",
        worker_name="financial_model_worker",
        sub_query="Build a simple profitability bridge for BYD using collected evidence.",
        allowed_tools=["python_sandbox"],
        done_condition="Produce one chart-backed modeling output.",
        constraints=["Use only the sandbox output"],
        llm=_FakeWorkerLLM(),
    )

    assert result["raw_evidence"][0]["artifacts"][0]["title"] == "Profit Bridge"
    assert result["raw_evidence"][0]["artifacts"][0]["artifact_kind"] == "chart"


@pytest.mark.asyncio
async def test_run_research_task_includes_sandbox_attachments_in_final_report_event(monkeypatch, tmp_path):
    import app.research.service as service

    chart_path = tmp_path / "byd_margin_trend.png"
    chart_path.write_bytes(b"fake image")

    appended_events = []
    file_artifacts = []

    worker_result = {
        "worker_name": "financial_model_worker",
        "sub_query": "Model BYD margin scenarios for 2025.",
        "status": "completed",
        "allowed_tools": ["fin_api", "python_sandbox"],
        "raw_evidence": [
            {
                "source": "python_sandbox:run-1",
                "content": "Sandbox completed with chart output.",
                "score": 0.9,
                "published_at": None,
                "artifacts": [
                    {
                        "path": str(chart_path),
                        "title": "BYD Margin Trend",
                        "media_type": "image/png",
                        "artifact_kind": "chart",
                    }
                ],
            }
        ],
        "reflection": {"status": "completed", "done_condition_met": True},
        "compact": {
            "summary": "The sandbox generated a BYD margin trend chart.",
            "confidence": 0.92,
            "open_questions": [],
            "evidence_ids": ["python_sandbox:run-1"],
            "key_findings": ["Margin trend chart generated"],
        },
    }

    class _DummyGraph:
        async def astream(self, initial_state, config=None):
            yield {"planner": {"worker_tasks": []}}
            yield {"retriever": {"worker_results": [worker_result]}}
            yield {
                "writer": {
                    "report_draft": "# Report\n\nThe sandbox chart supports the scenario analysis. [Source ID: python_sandbox:run-1]",
                    "final_report": "# Report\n\nThe sandbox chart supports the scenario analysis. [Source ID: python_sandbox:run-1]",
                }
            }

    monkeypatch.setattr(service, "get_task_memory", lambda task_id: {"task": {"title": "BYD report"}, "messages": []})
    monkeypatch.setattr(service, "create_session", lambda **kwargs: "session-1")
    monkeypatch.setattr(service, "append_message", lambda **kwargs: "message-1")
    monkeypatch.setattr(service, "upsert_working_memory_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(service, "upsert_task_memory_state", lambda **kwargs: {})
    monkeypatch.setattr(service, "append_worker_run", lambda **kwargs: "worker-run-1")
    monkeypatch.setattr(service, "write_markdown_artifact", lambda **kwargs: {"artifact_id": "report-md"})
    monkeypatch.setattr(service, "upsert_task", lambda **kwargs: None)
    monkeypatch.setattr(service, "finish_session", lambda *args, **kwargs: None)
    monkeypatch.setattr(service.research_memory, "persist_task_memory_artifacts", lambda **kwargs: {"semantic_facts": []})
    monkeypatch.setattr(service, "app_graph", _DummyGraph())

    def fake_append_event(**kwargs):
        appended_events.append(kwargs)
        return "event-1"

    def fake_register_file_artifact(**kwargs):
        file_artifacts.append(kwargs)
        return {
            "artifact_id": "artifact-chart-1",
            "artifact_type": kwargs["artifact_type"],
            "title": kwargs["title"],
            "artifact_path": kwargs["artifact_path"],
            "json_content": kwargs.get("json_content") or {},
        }

    monkeypatch.setattr(service, "append_event", fake_append_event)
    monkeypatch.setattr(service, "register_file_artifact", fake_register_file_artifact, raising=False)

    await service.run_research_task(task_id="task-1", query="Analyze BYD 2025 strategy")

    final_report_event = next(evt for evt in appended_events if evt["event_type"] == "final_report")
    attachments = final_report_event["payload"]["attachments"]

    assert file_artifacts
    assert attachments[0]["artifact_id"] == "artifact-chart-1"
    assert attachments[0]["title"] == "BYD Margin Trend"
    assert attachments[0]["url"].endswith("/api/v1/research/artifact/artifact-chart-1/file")


def test_synthesis_prompt_compacts_large_raw_evidence():
    import app.research.agents as agents

    oversized_evidence = "A" * 40000
    prompt = agents._synthesis_prompt(
        original_query="Analyze BYD's 2025 strategy.",
        memory_summary="",
        worker_results=[
            {
                "worker_name": "strategy_worker",
                "sub_query": "Analyze BYD's 2025 strategy.",
                "status": "partial",
                "allowed_tools": ["web", "crawler"],
                "raw_evidence": [
                    {
                        "source": "https://example.com/byd",
                        "content": oversized_evidence,
                        "score": 0.9,
                        "published_at": "2026-03-23",
                    }
                ],
                "reflection": {
                    "status": "needs_retry",
                    "done_condition_met": False,
                    "retry_recommended": True,
                },
                "compact": {
                    "summary": "Evidence is incomplete but relevant.",
                    "confidence": 0.4,
                    "open_questions": ["Need more direct evidence"],
                    "evidence_ids": ["https://example.com/byd"],
                    "key_findings": ["One incomplete source found"],
                },
            }
        ],
    )

    assert len(prompt) < 20000
    assert oversized_evidence not in prompt
