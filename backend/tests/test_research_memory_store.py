import importlib
import os
import uuid
from types import SimpleNamespace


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


def test_working_memory_snapshot_round_trip():
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )

    import app.core.config as config
    import app.research.store as store

    importlib.reload(config)
    importlib.reload(store)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    snapshot = {
        "current_goal": "研究比亚迪2025年战略布局",
        "constraints": ["只看A股公告", "优先冷启动数据"],
        "current_plan": {"steps": ["load memory", "query qdrant"]},
        "recent_errors": [{"message": "timeout on first fetch"}],
        "recent_turns": [{"role": "user", "content": "请分析比亚迪"}],
        "last_manager_compact": {"task_goal": "分析比亚迪"},
    }

    store.upsert_working_memory_snapshot(task_id=task_id, snapshot=snapshot)
    loaded = store.get_working_memory_snapshot(task_id)

    assert loaded is not None
    assert loaded["task_id"] == task_id
    assert loaded["snapshot"]["current_goal"] == snapshot["current_goal"]
    assert loaded["snapshot"]["constraints"] == snapshot["constraints"]


def test_task_memory_state_round_trip():
    os.environ["POSTGRES_DSN"] = os.environ.get(
        "POSTGRES_DSN",
        "postgresql://economyagent:economyagent@localhost:5434/economyagent",
    )

    import app.core.config as config
    import app.research.store as store

    importlib.reload(config)
    importlib.reload(store)

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    state = {
        "global_goal": "搭建科技公司知识图谱",
        "global_plan": ["extract relations", "write semantic facts"],
        "current_progress": ["seeded top50 companies"],
        "known_facts": ["manager can query memory directly"],
        "open_questions": ["whether to split by task or globally"],
        "last_report_markdown": "# Report",
        "last_worker_artifacts": [{"artifact_type": "worker_worklog_md"}],
    }

    store.upsert_task_memory_state(task_id=task_id, state=state)
    loaded = store.get_task_memory_state(task_id)

    assert loaded is not None
    assert loaded["task_id"] == task_id
    assert loaded["state"]["global_goal"] == state["global_goal"]
    assert loaded["state"]["known_facts"] == state["known_facts"]


def test_episodic_memory_helpers_use_dedicated_qdrant_store():
    import app.research.memory as memory

    captured: dict[str, object] = {}

    def fake_upsert_text_chunks(**kwargs):
        captured["upsert"] = kwargs
        return ["episode-point-1"]

    def fake_search_text_chunks(query, max_results=3, **kwargs):
        captured["search"] = {
            "query": query,
            "max_results": max_results,
            "kwargs": kwargs,
        }
        return [{"content": "episodic hit", "source": "episodic:1", "score": 0.91}]

    memory.qdrant_store = SimpleNamespace(  # type: ignore[attr-defined]
        upsert_text_chunks=fake_upsert_text_chunks,
        search_text_chunks=fake_search_text_chunks,
    )
    memory.settings.EPISODIC_QDRANT_COLLECTION = "research_episodic_memory_test"

    point_ids = memory.store_episodic_memory(
        task_id="task_episodic_1",
        text="BYD 2025 年财报显示动力电池与整车业务继续协同。",
        title="BYD 财报摘录",
        source="cninfo",
        published_at="2026-03-15",
        company_nodes=["002594"],
        evidence_refs=["source-1"],
        metadata={"kind": "report_excerpt"},
    )

    assert point_ids == ["episode-point-1"]
    upsert = captured["upsert"]
    assert isinstance(upsert, dict)
    assert upsert["collection_name"] == "research_episodic_memory_test"
    assert upsert["doc_id"]
    assert upsert["payload_common"]["task_id"] == "task_episodic_1"
    assert upsert["payload_common"]["memory_type"] == "episodic"
    assert upsert["payload_common"]["company_nodes"] == ["002594"]

    hits = memory.recall_episodic_memory("BYD 财报", task_id="task_episodic_1", limit=2)
    assert hits[0]["source"] == "episodic:1"
    search = captured["search"]
    assert isinstance(search, dict)
    assert search["kwargs"]["collection_name"] == "research_episodic_memory_test"
    assert search["kwargs"]["query_filter"] is not None
    assert search["kwargs"]["seed_demo"] is False


def test_semantic_memory_helpers_use_semantic_graph_store():
    import app.research.memory as memory

    captured: dict[str, object] = {}

    def fake_upsert_semantic_memory(**kwargs):
        captured["upsert"] = kwargs
        return "semantic-memory-1"

    def fake_search_semantic_memory(query, max_results=3, **kwargs):
        captured["search"] = {
            "query": query,
            "max_results": max_results,
            "kwargs": kwargs,
        }
        return [{"content": "semantic hit", "source": "semantic:1", "score": 0.82}]

    memory.neo4j_store = SimpleNamespace(  # type: ignore[attr-defined]
        upsert_semantic_memory=fake_upsert_semantic_memory,
        search_semantic_memory=fake_search_semantic_memory,
    )

    memory_id = memory.store_semantic_memory(
        content="比亚迪长期关注动力电池和整车协同。",
        subject="比亚迪",
        relation="FOCUSES_ON",
        object="动力电池",
        source_task_id="task_semantic_1",
        confidence=0.96,
        evidence_refs=["source-9"],
        metadata={"scope": "project_global"},
    )

    assert memory_id == "semantic-memory-1"
    upsert = captured["upsert"]
    assert isinstance(upsert, dict)
    assert upsert["subject"] == "比亚迪"
    assert upsert["relation"] == "FOCUSES_ON"
    assert upsert["object"] == "动力电池"
    assert upsert["source_task_id"] == "task_semantic_1"

    hits = memory.recall_semantic_memory("比亚迪", limit=2)
    assert hits[0]["source"] == "semantic:1"
    search = captured["search"]
    assert isinstance(search, dict)
    assert search["query"] == "比亚迪"
    assert search["max_results"] == 2
