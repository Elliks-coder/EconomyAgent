from __future__ import annotations

import importlib
import os

from fastapi.testclient import TestClient


def test_configure_langsmith_environment_sets_runtime_env(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test_key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "EconomyAgent")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    import app.core.config as config
    import app.core.langsmith as langsmith_core

    importlib.reload(config)
    importlib.reload(langsmith_core)

    status = langsmith_core.configure_langsmith()

    assert status["enabled"] is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_test_key"
    assert os.environ["LANGSMITH_PROJECT"] == "EconomyAgent"


def test_langsmith_routes_delegate_to_services(monkeypatch):
    import app.api.routes as routes
    import main as main_app

    monkeypatch.setattr(
        routes,
        "get_langsmith_status",
        lambda: {
            "enabled": True,
            "project": "EconomyAgent",
            "endpoint": "https://api.smith.langchain.com",
            "has_api_key": True,
        },
        raising=False,
    )
    monkeypatch.setattr(
        routes,
        "list_langsmith_datasets",
        lambda limit=20: [{"id": "ds_1", "name": "research-prod"}],
        raising=False,
    )
    monkeypatch.setattr(
        routes,
        "create_langsmith_dataset",
        lambda name, description=None: {"id": "ds_1", "name": name, "description": description},
        raising=False,
    )
    monkeypatch.setattr(
        routes,
        "create_langsmith_examples",
        lambda dataset_name, examples: {"dataset_name": dataset_name, "created": len(examples)},
        raising=False,
    )
    monkeypatch.setattr(
        routes,
        "create_dataset_examples_from_task",
        lambda dataset_name, task_id: {"dataset_name": dataset_name, "task_id": task_id, "created": 1},
        raising=False,
    )

    client = TestClient(main_app.app)

    status_resp = client.get("/api/v1/langsmith/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["enabled"] is True

    list_resp = client.get("/api/v1/langsmith/datasets")
    assert list_resp.status_code == 200
    assert list_resp.json()[0]["name"] == "research-prod"

    create_resp = client.post(
        "/api/v1/langsmith/datasets",
        json={"name": "research-prod", "description": "production traces"},
    )
    assert create_resp.status_code == 200
    assert create_resp.json()["name"] == "research-prod"

    examples_resp = client.post(
        "/api/v1/langsmith/datasets/research-prod/examples",
        json={
            "examples": [
                {
                    "inputs": {"query": "Analyze BYD"},
                    "outputs": {"final_report": "report"},
                    "metadata": {"source": "manual"},
                }
            ]
        },
    )
    assert examples_resp.status_code == 200
    assert examples_resp.json()["created"] == 1

    export_resp = client.post("/api/v1/langsmith/datasets/research-prod/from-task/task_123")
    assert export_resp.status_code == 200
    assert export_resp.json()["task_id"] == "task_123"


def test_create_dataset_examples_from_task_builds_report_example(monkeypatch):
    import app.eval.langsmith_datasets as datasets

    captured = {}

    class _FakeClient:
        def list_datasets(self, dataset_name=None, limit=100):
            yield type("Dataset", (), {"id": "ds_1", "name": dataset_name or "research-prod"})()

        def create_examples(self, *, dataset_id, examples):
            captured["dataset_id"] = dataset_id
            captured["examples"] = examples
            return None

    monkeypatch.setattr(datasets, "get_langsmith_client", lambda: _FakeClient(), raising=False)
    monkeypatch.setattr(
        datasets,
        "get_task_detail",
        lambda task_id: {
            "task": {
                "task_id": task_id,
                "root_query": "Analyze BYD 2025 strategy",
                "status": "completed",
                "final_report": "# Report",
            },
            "worker_runs": [
                {"worker_name": "battery_worker", "status": "partial"},
                {"worker_name": "financial_worker", "status": "completed"},
            ],
        },
        raising=False,
    )

    result = datasets.create_dataset_examples_from_task("research-prod", "task_123")

    assert result["created"] == 1
    assert captured["dataset_id"] == "ds_1"
    assert captured["examples"][0]["inputs"]["query"] == "Analyze BYD 2025 strategy"
    assert captured["examples"][0]["outputs"]["final_report"] == "# Report"
    assert captured["examples"][0]["metadata"]["task_id"] == "task_123"
