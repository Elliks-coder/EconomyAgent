import importlib
import os
import uuid

from fastapi.testclient import TestClient


def test_research_history_routes_return_persisted_tasks():
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )

    import app.core.config as config
    import app.research.store as store
    import main as main_app

    importlib.reload(config)
    importlib.reload(store)
    importlib.reload(main_app)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    session_id = store.create_session(task_id=task_id, title="API history task", root_query="比亚迪")
    store.append_message(task_id=task_id, session_id=session_id, role="user", content="比亚迪财报")
    store.append_message(task_id=task_id, session_id=session_id, role="assistant", content="收到")
    store.upsert_task(task_id=task_id, title="API history task", status="completed", root_query="比亚迪")

    client = TestClient(main_app.app)
    list_resp = client.get("/api/v1/research/tasks")
    assert list_resp.status_code == 200
    tasks = list_resp.json()
    assert any(t["task_id"] == task_id for t in tasks)

    detail_resp = client.get(f"/api/v1/research/task/{task_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["task"]["task_id"] == task_id
    assert len(detail["messages"]) == 2


def test_research_task_creation_accepts_existing_task_id(monkeypatch):
    import app.api.routes as routes
    import main as main_app

    captured = {}

    async def fake_run_research_task(*, task_id: str, query: str, persist_history: bool = True):
        captured["task_id"] = task_id
        captured["query"] = query
        captured["persist_history"] = persist_history

    def fake_create_task(coro):
        captured["scheduled"] = True
        frame = getattr(coro, "cr_frame", None)
        if frame is not None:
            captured["task_id"] = frame.f_locals.get("task_id")
            captured["query"] = frame.f_locals.get("query")
            captured["persist_history"] = frame.f_locals.get("persist_history")
        coro.close()
        return coro

    def fake_upsert_task(**kwargs):
        captured["upsert_task"] = kwargs

    monkeypatch.setattr(routes, "run_research_task", fake_run_research_task)
    monkeypatch.setattr(routes.asyncio, "create_task", fake_create_task)
    monkeypatch.setattr(routes, "upsert_task", fake_upsert_task, raising=False)

    client = TestClient(main_app.app)
    resp = client.post(
        "/api/v1/research/task",
        json={"query": "比亚迪", "task_id": "task_manual_001"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["task_id"] == "task_manual_001"
    assert captured["scheduled"] is True
    assert captured["task_id"] == "task_manual_001"
    assert captured["query"] == "比亚迪"
    assert captured["upsert_task"]["task_id"] == "task_manual_001"
    assert captured["upsert_task"]["status"] == "pending"
    assert captured["upsert_task"]["root_query"] == "比亚迪"
