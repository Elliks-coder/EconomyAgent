from __future__ import annotations

from typing import Any, Iterable

from app.core.langsmith import get_langsmith_client
from app.research.store import get_task_detail


def _require_client():
    client = get_langsmith_client()
    if client is None:
        raise RuntimeError("LangSmith is not configured or the SDK is unavailable.")
    return client


def _serialize_dataset(dataset: Any) -> dict[str, Any]:
    return {
        "id": str(getattr(dataset, "id", "") or ""),
        "name": getattr(dataset, "name", None),
        "description": getattr(dataset, "description", None),
        "data_type": getattr(dataset, "data_type", None),
        "created_at": str(getattr(dataset, "created_at", "") or ""),
    }


def _serialize_example(example: Any) -> dict[str, Any]:
    return {
        "id": str(getattr(example, "id", "") or ""),
        "inputs": getattr(example, "inputs", {}) or {},
        "outputs": getattr(example, "outputs", {}) or {},
        "metadata": getattr(example, "metadata", {}) or {},
        "created_at": str(getattr(example, "created_at", "") or ""),
    }


def _find_dataset(client: Any, dataset_name: str):
    for dataset in client.list_datasets(dataset_name=dataset_name, limit=1):
        return dataset
    raise ValueError(f"LangSmith dataset '{dataset_name}' was not found.")


def list_langsmith_datasets(limit: int = 20) -> list[dict[str, Any]]:
    client = _require_client()
    return [_serialize_dataset(dataset) for dataset in client.list_datasets(limit=limit)]


def create_langsmith_dataset(name: str, description: str | None = None) -> dict[str, Any]:
    client = _require_client()
    dataset = client.create_dataset(dataset_name=name, description=description)
    return _serialize_dataset(dataset)


def list_langsmith_examples(dataset_name: str, limit: int = 20) -> list[dict[str, Any]]:
    client = _require_client()
    dataset = _find_dataset(client, dataset_name)
    return [_serialize_example(example) for example in client.list_examples(dataset_id=dataset.id, limit=limit)]


def _normalize_examples(examples: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for example in examples or []:
        if not isinstance(example, dict):
            continue
        normalized.append(
            {
                "inputs": dict(example.get("inputs") or {}),
                "outputs": dict(example.get("outputs") or {}),
                "metadata": dict(example.get("metadata") or {}),
            }
        )
    return normalized


def create_langsmith_examples(dataset_name: str, examples: Iterable[dict[str, Any]]) -> dict[str, Any]:
    client = _require_client()
    dataset = _find_dataset(client, dataset_name)
    normalized = _normalize_examples(examples)
    client.create_examples(dataset_id=dataset.id, examples=normalized)
    return {
        "dataset_name": dataset_name,
        "dataset_id": str(dataset.id),
        "created": len(normalized),
    }


def create_dataset_examples_from_task(dataset_name: str, task_id: str) -> dict[str, Any]:
    detail = get_task_detail(task_id)
    if not detail:
        raise ValueError(f"Research task '{task_id}' was not found.")

    task = detail.get("task") or {}
    final_report = str(task.get("final_report") or "").strip()
    if not final_report:
        raise ValueError("Research task does not contain a final report to export.")

    worker_runs = detail.get("worker_runs") or []
    example = {
        "inputs": {
            "query": str(task.get("root_query") or "").strip(),
        },
        "outputs": {
            "final_report": final_report,
        },
        "metadata": {
            "task_id": str(task.get("task_id") or task_id),
            "status": str(task.get("status") or ""),
            "source": "economyagent.research_task",
            "worker_runs": [
                {
                    "worker_name": str(worker.get("worker_name") or ""),
                    "status": str(worker.get("status") or ""),
                }
                for worker in worker_runs
            ],
        },
    }
    result = create_langsmith_examples(dataset_name, [example])
    return {**result, "task_id": str(task.get("task_id") or task_id)}
