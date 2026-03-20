import importlib
import os
import uuid


def test_research_memory_store_persists_task_history_and_detail():
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )

    import app.core.config as config
    import app.research.store as store

    importlib.reload(config)
    importlib.reload(store)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    session_id = store.create_session(task_id=task_id, title="BYD research")
    store.upsert_task(
        task_id=task_id,
        title="BYD research",
        status="running",
        root_query="比亚迪在2025年的战略布局是什么？",
    )
    store.append_message(task_id=task_id, role="user", content="比亚迪在2025年的战略布局是什么？")
    store.append_message(task_id=task_id, role="assistant", content="我先拆解问题。")
    store.append_event(
        task_id=task_id,
        session_id=session_id,
        event_type="manager_plan",
        payload={"worker_count": 2, "reflection_rounds": 1},
    )
    store.append_worker_run(
        task_id=task_id,
        session_id=session_id,
        worker_name="worker-1",
        sub_query="比亚迪动力电池布局",
        tools=["vector", "web"],
        reflection={"needs_more_search": False},
        compact={"summary": "BYD 在动力电池和整车一体化上持续布局。"},
        status="completed",
    )
    store.upsert_task(
        task_id=task_id,
        title="BYD research",
        status="completed",
        root_query="比亚迪在2025年的战略布局是什么？",
        summary="围绕电池、整车和海外市场形成三条主线。",
        final_report="最终报告",
    )

    detail = store.get_task_detail(task_id)
    assert detail is not None
    assert detail["task"]["task_id"] == task_id
    assert detail["task"]["status"] == "completed"
    assert detail["task"]["summary"] == "围绕电池、整车和海外市场形成三条主线。"
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"
    assert len(detail["events"]) == 1
    assert detail["events"][0]["event_type"] == "manager_plan"
    assert len(detail["worker_runs"]) == 1
    assert detail["worker_runs"][0]["worker_name"] == "worker-1"


def test_research_memory_store_lists_tasks_for_history_bar():
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )

    import app.core.config as config
    import app.research.store as store

    importlib.reload(config)
    importlib.reload(store)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    store.upsert_task(
        task_id=task_id,
        title="History bar task",
        status="running",
        root_query="测试历史栏任务列表",
    )

    tasks = store.list_tasks(limit=20)
    assert any(t["task_id"] == task_id for t in tasks)
