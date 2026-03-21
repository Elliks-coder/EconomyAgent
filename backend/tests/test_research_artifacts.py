import importlib
import os
import uuid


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
