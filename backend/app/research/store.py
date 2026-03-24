from __future__ import annotations

import threading
import uuid
from typing import Any, Dict, List, Optional

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Json

from app.core.config import settings

_SCHEMA_LOCK = threading.Lock()
_SCHEMA_READY = False


def _connect() -> psycopg.Connection:
    return psycopg.connect(settings.POSTGRES_DSN, row_factory=dict_row)


def _sanitize_text(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).replace("\x00", "")


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {_sanitize_text(key) or "": _sanitize_json_value(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, str):
        return value.replace("\x00", "")
    return value


def ensure_schema() -> None:
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return

    with _SCHEMA_LOCK:
        if _SCHEMA_READY:
            return

        ddl = """
        CREATE TABLE IF NOT EXISTS research_tasks (
          task_id TEXT PRIMARY KEY,
          title TEXT,
          root_query TEXT,
          status TEXT NOT NULL DEFAULT 'pending',
          summary TEXT,
          final_report TEXT,
          last_session_id UUID,
          metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE IF NOT EXISTS research_task_sessions (
          session_id UUID PRIMARY KEY,
          task_id TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
          title TEXT,
          root_query TEXT,
          summary_snapshot TEXT,
          status TEXT NOT NULL DEFAULT 'running',
          metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          finished_at TIMESTAMPTZ
        );

        CREATE TABLE IF NOT EXISTS research_task_messages (
          message_id UUID PRIMARY KEY,
          task_id TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
          session_id UUID REFERENCES research_task_sessions(session_id) ON DELETE SET NULL,
          turn_index INTEGER NOT NULL,
          role TEXT NOT NULL,
          content TEXT NOT NULL,
          metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_research_task_messages_task_turn
          ON research_task_messages (task_id, turn_index);

        CREATE TABLE IF NOT EXISTS research_task_events (
          event_id UUID PRIMARY KEY,
          task_id TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
          session_id UUID REFERENCES research_task_sessions(session_id) ON DELETE SET NULL,
          seq BIGSERIAL,
          event_type TEXT NOT NULL,
          payload JSONB NOT NULL,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_research_task_events_task_seq
          ON research_task_events (task_id, seq);

        CREATE TABLE IF NOT EXISTS research_worker_runs (
          worker_run_id UUID PRIMARY KEY,
          task_id TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
          session_id UUID REFERENCES research_task_sessions(session_id) ON DELETE SET NULL,
          worker_name TEXT NOT NULL,
          sub_query TEXT NOT NULL,
          tools JSONB NOT NULL DEFAULT '[]'::jsonb,
          reflection JSONB NOT NULL DEFAULT '{}'::jsonb,
          compact JSONB NOT NULL DEFAULT '{}'::jsonb,
          status TEXT NOT NULL,
          confidence REAL,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_research_worker_runs_task_created
          ON research_worker_runs (task_id, created_at DESC);

        CREATE TABLE IF NOT EXISTS research_working_memory_snapshots (
          task_id TEXT PRIMARY KEY REFERENCES research_tasks(task_id) ON DELETE CASCADE,
          session_id UUID REFERENCES research_task_sessions(session_id) ON DELETE SET NULL,
          snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
          metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE IF NOT EXISTS research_task_memory_states (
          task_id TEXT PRIMARY KEY REFERENCES research_tasks(task_id) ON DELETE CASCADE,
          session_id UUID REFERENCES research_task_sessions(session_id) ON DELETE SET NULL,
          state JSONB NOT NULL DEFAULT '{}'::jsonb,
          metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE IF NOT EXISTS research_artifacts (
          artifact_id UUID PRIMARY KEY,
          task_id TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
          session_id UUID REFERENCES research_task_sessions(session_id) ON DELETE SET NULL,
          worker_run_id UUID REFERENCES research_worker_runs(worker_run_id) ON DELETE SET NULL,
          artifact_type TEXT NOT NULL,
          title TEXT,
          artifact_path TEXT NOT NULL,
          markdown_content TEXT NOT NULL,
          json_content JSONB NOT NULL DEFAULT '{}'::jsonb,
          evidence_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_research_artifacts_task_created
          ON research_artifacts (task_id, created_at DESC);
        """

        with _connect() as conn:
            conn.execute(ddl)

        _SCHEMA_READY = True


def upsert_task(
    *,
    task_id: str,
    title: str | None = None,
    root_query: str | None = None,
    status: str | None = None,
    summary: str | None = None,
    final_report: str | None = None,
    last_session_id: str | None = None,
    metadata: Dict[str, Any] | None = None,
) -> None:
    ensure_schema()
    sql = """
    INSERT INTO research_tasks (
      task_id, title, root_query, status, summary, final_report, last_session_id, metadata
    ) VALUES (
      %(task_id)s, %(title)s, %(root_query)s, %(status)s, %(summary)s, %(final_report)s, %(last_session_id)s, %(metadata)s
    )
    ON CONFLICT (task_id) DO UPDATE SET
      title = COALESCE(EXCLUDED.title, research_tasks.title),
      root_query = COALESCE(EXCLUDED.root_query, research_tasks.root_query),
      status = COALESCE(EXCLUDED.status, research_tasks.status),
      summary = COALESCE(EXCLUDED.summary, research_tasks.summary),
      final_report = COALESCE(EXCLUDED.final_report, research_tasks.final_report),
      last_session_id = COALESCE(EXCLUDED.last_session_id, research_tasks.last_session_id),
      metadata = COALESCE(EXCLUDED.metadata, research_tasks.metadata),
      updated_at = now()
    """
    params = {
        "task_id": str(task_id),
        "title": _sanitize_text(title),
        "root_query": _sanitize_text(root_query),
        "status": _sanitize_text(status or "pending"),
        "summary": _sanitize_text(summary),
        "final_report": _sanitize_text(final_report),
        "last_session_id": uuid.UUID(str(last_session_id)) if last_session_id else None,
        "metadata": Json(_sanitize_json_value(metadata or {})),
    }
    with _connect() as conn:
        conn.execute(sql, params)


def create_session(
    *,
    task_id: str,
    title: str | None = None,
    root_query: str | None = None,
    summary_snapshot: str | None = None,
    status: str = "running",
    metadata: Dict[str, Any] | None = None,
) -> str:
    ensure_schema()
    session_id = str(uuid.uuid4())
    upsert_task(
        task_id=task_id,
        title=title,
        root_query=root_query,
        status=status,
        last_session_id=session_id,
        metadata=metadata,
    )
    sql = """
    INSERT INTO research_task_sessions (
      session_id, task_id, title, root_query, summary_snapshot, status, metadata
    ) VALUES (
      %(session_id)s, %(task_id)s, %(title)s, %(root_query)s, %(summary_snapshot)s, %(status)s, %(metadata)s
    )
    """
    params = {
        "session_id": uuid.UUID(session_id),
        "task_id": str(task_id),
        "title": _sanitize_text(title),
        "root_query": _sanitize_text(root_query),
        "summary_snapshot": _sanitize_text(summary_snapshot),
        "status": _sanitize_text(status),
        "metadata": Json(_sanitize_json_value(metadata or {})),
    }
    with _connect() as conn:
        conn.execute(sql, params)
    return session_id


def _resolve_session_id(task_id: str, session_id: str | None) -> str | None:
    if session_id:
        return str(session_id)
    ensure_schema()
    sql = """
    SELECT last_session_id::text AS last_session_id
    FROM research_tasks
    WHERE task_id = %(task_id)s
    """
    with _connect() as conn:
        row = conn.execute(sql, {"task_id": str(task_id)}).fetchone()
    return row["last_session_id"] if row and row.get("last_session_id") else None


def append_message(
    *,
    task_id: str,
    role: str,
    content: str,
    session_id: str | None = None,
    turn_index: int | None = None,
    metadata: Dict[str, Any] | None = None,
) -> str:
    ensure_schema()
    session_id = _resolve_session_id(task_id, session_id)
    message_id = str(uuid.uuid4())
    if turn_index is None:
        sql_turn = """
        SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_turn
        FROM research_task_messages
        WHERE task_id = %(task_id)s
        """
        with _connect() as conn:
            row = conn.execute(sql_turn, {"task_id": str(task_id)}).fetchone()
            turn_index = int((row or {}).get("next_turn") or 1)

    sql = """
    INSERT INTO research_task_messages (
      message_id, task_id, session_id, turn_index, role, content, metadata
    ) VALUES (
      %(message_id)s, %(task_id)s, %(session_id)s, %(turn_index)s, %(role)s, %(content)s, %(metadata)s
    )
    """
    params = {
        "message_id": uuid.UUID(message_id),
        "task_id": str(task_id),
        "session_id": uuid.UUID(session_id) if session_id else None,
        "turn_index": int(turn_index),
        "role": _sanitize_text(role),
        "content": _sanitize_text(content) or "",
        "metadata": Json(_sanitize_json_value(metadata or {})),
    }
    with _connect() as conn:
        conn.execute(sql, params)
        conn.execute(
            """
            UPDATE research_tasks
            SET updated_at = now()
            WHERE task_id = %(task_id)s
            """,
            {"task_id": str(task_id)},
        )
    return message_id


def append_event(
    *,
    task_id: str,
    session_id: str | None,
    event_type: str,
    payload: Dict[str, Any] | None = None,
) -> str:
    ensure_schema()
    event_id = str(uuid.uuid4())
    sql = """
    INSERT INTO research_task_events (
      event_id, task_id, session_id, event_type, payload
    ) VALUES (
      %(event_id)s, %(task_id)s, %(session_id)s, %(event_type)s, %(payload)s
    )
    """
    params = {
        "event_id": uuid.UUID(event_id),
        "task_id": str(task_id),
        "session_id": uuid.UUID(session_id) if session_id else None,
        "event_type": _sanitize_text(event_type) or "event",
        "payload": Json(_sanitize_json_value(payload or {})),
    }
    with _connect() as conn:
        conn.execute(sql, params)
        conn.execute(
            """
            UPDATE research_tasks
            SET updated_at = now()
            WHERE task_id = %(task_id)s
            """,
            {"task_id": str(task_id)},
        )
    return event_id


def append_worker_run(
    *,
    task_id: str,
    session_id: str | None,
    worker_name: str,
    sub_query: str,
    tools: List[str] | None = None,
    reflection: Dict[str, Any] | None = None,
    compact: Dict[str, Any] | None = None,
    status: str = "completed",
    confidence: float | None = None,
) -> str:
    ensure_schema()
    worker_run_id = str(uuid.uuid4())
    sql = """
    INSERT INTO research_worker_runs (
      worker_run_id, task_id, session_id, worker_name, sub_query, tools,
      reflection, compact, status, confidence
    ) VALUES (
      %(worker_run_id)s, %(task_id)s, %(session_id)s, %(worker_name)s, %(sub_query)s, %(tools)s,
      %(reflection)s, %(compact)s, %(status)s, %(confidence)s
    )
    """
    params = {
        "worker_run_id": uuid.UUID(worker_run_id),
        "task_id": str(task_id),
        "session_id": uuid.UUID(session_id) if session_id else None,
        "worker_name": _sanitize_text(worker_name) or "worker",
        "sub_query": _sanitize_text(sub_query) or "",
        "tools": Json(_sanitize_json_value(tools or [])),
        "reflection": Json(_sanitize_json_value(reflection or {})),
        "compact": Json(_sanitize_json_value(compact or {})),
        "status": _sanitize_text(status) or "completed",
        "confidence": confidence,
    }
    with _connect() as conn:
        conn.execute(sql, params)
        conn.execute(
            """
            UPDATE research_tasks
            SET updated_at = now()
            WHERE task_id = %(task_id)s
            """,
            {"task_id": str(task_id)},
        )
    return worker_run_id


def _ensure_task_exists(task_id: str) -> None:
    if _fetch_task_row(task_id) is None:
        upsert_task(task_id=task_id)


def upsert_working_memory_snapshot(
    *,
    task_id: str,
    snapshot: Dict[str, Any] | None,
    session_id: str | None = None,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    ensure_schema()
    _ensure_task_exists(task_id)
    sql = """
    INSERT INTO research_working_memory_snapshots (
      task_id, session_id, snapshot, metadata
    ) VALUES (
      %(task_id)s, %(session_id)s, %(snapshot)s, %(metadata)s
    )
    ON CONFLICT (task_id) DO UPDATE SET
      session_id = COALESCE(EXCLUDED.session_id, research_working_memory_snapshots.session_id),
      snapshot = EXCLUDED.snapshot,
      metadata = COALESCE(EXCLUDED.metadata, research_working_memory_snapshots.metadata),
      updated_at = now()
    RETURNING task_id, session_id::text AS session_id, snapshot, metadata,
              created_at::text AS created_at, updated_at::text AS updated_at
    """
    params = {
        "task_id": str(task_id),
        "session_id": uuid.UUID(str(session_id)) if session_id else None,
        "snapshot": Json(_sanitize_json_value(snapshot or {})),
        "metadata": Json(_sanitize_json_value(metadata or {})),
    }
    with _connect() as conn:
        row = conn.execute(sql, params).fetchone()
    return dict(row) if row else {"task_id": str(task_id), "snapshot": snapshot or {}, "metadata": metadata or {}}


def get_working_memory_snapshot(task_id: str) -> Optional[Dict[str, Any]]:
    ensure_schema()
    sql = """
    SELECT
      task_id,
      session_id::text AS session_id,
      snapshot,
      metadata,
      created_at::text AS created_at,
      updated_at::text AS updated_at
    FROM research_working_memory_snapshots
    WHERE task_id = %(task_id)s
    """
    with _connect() as conn:
        row = conn.execute(sql, {"task_id": str(task_id)}).fetchone()
    return dict(row) if row else None


def upsert_task_memory_state(
    *,
    task_id: str,
    state: Dict[str, Any] | None,
    session_id: str | None = None,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    ensure_schema()
    _ensure_task_exists(task_id)
    sql = """
    INSERT INTO research_task_memory_states (
      task_id, session_id, state, metadata
    ) VALUES (
      %(task_id)s, %(session_id)s, %(state)s, %(metadata)s
    )
    ON CONFLICT (task_id) DO UPDATE SET
      session_id = COALESCE(EXCLUDED.session_id, research_task_memory_states.session_id),
      state = EXCLUDED.state,
      metadata = COALESCE(EXCLUDED.metadata, research_task_memory_states.metadata),
      updated_at = now()
    RETURNING task_id, session_id::text AS session_id, state, metadata,
              created_at::text AS created_at, updated_at::text AS updated_at
    """
    params = {
        "task_id": str(task_id),
        "session_id": uuid.UUID(str(session_id)) if session_id else None,
        "state": Json(_sanitize_json_value(state or {})),
        "metadata": Json(_sanitize_json_value(metadata or {})),
    }
    with _connect() as conn:
        row = conn.execute(sql, params).fetchone()
    return dict(row) if row else {"task_id": str(task_id), "state": state or {}, "metadata": metadata or {}}


def get_task_memory_state(task_id: str) -> Optional[Dict[str, Any]]:
    ensure_schema()
    sql = """
    SELECT
      task_id,
      session_id::text AS session_id,
      state,
      metadata,
      created_at::text AS created_at,
      updated_at::text AS updated_at
    FROM research_task_memory_states
    WHERE task_id = %(task_id)s
    """
    with _connect() as conn:
        row = conn.execute(sql, {"task_id": str(task_id)}).fetchone()
    return dict(row) if row else None


def upsert_artifact_metadata(
    *,
    artifact_id: str,
    task_id: str,
    session_id: str | None,
    worker_run_id: str | None,
    artifact_type: str,
    title: str,
    artifact_path: str,
    markdown_content: str,
    json_content: Dict[str, Any] | None = None,
    evidence_refs: List[str] | None = None,
) -> Dict[str, Any]:
    ensure_schema()
    _ensure_task_exists(task_id)
    sql = """
    INSERT INTO research_artifacts (
      artifact_id, task_id, session_id, worker_run_id, artifact_type, title,
      artifact_path, markdown_content, json_content, evidence_refs
    ) VALUES (
      %(artifact_id)s, %(task_id)s, %(session_id)s, %(worker_run_id)s, %(artifact_type)s, %(title)s,
      %(artifact_path)s, %(markdown_content)s, %(json_content)s, %(evidence_refs)s
    )
    ON CONFLICT (artifact_id) DO UPDATE SET
      task_id = EXCLUDED.task_id,
      session_id = EXCLUDED.session_id,
      worker_run_id = EXCLUDED.worker_run_id,
      artifact_type = EXCLUDED.artifact_type,
      title = EXCLUDED.title,
      artifact_path = EXCLUDED.artifact_path,
      markdown_content = EXCLUDED.markdown_content,
      json_content = EXCLUDED.json_content,
      evidence_refs = EXCLUDED.evidence_refs
    RETURNING
      artifact_id::text AS artifact_id,
      task_id,
      session_id::text AS session_id,
      worker_run_id::text AS worker_run_id,
      artifact_type,
      title,
      artifact_path,
      markdown_content,
      json_content,
      evidence_refs,
      created_at::text AS created_at
    """
    params = {
        "artifact_id": uuid.UUID(str(artifact_id)),
        "task_id": str(task_id),
        "session_id": uuid.UUID(str(session_id)) if session_id else None,
        "worker_run_id": uuid.UUID(str(worker_run_id)) if worker_run_id else None,
        "artifact_type": _sanitize_text(artifact_type) or "artifact",
        "title": _sanitize_text(title) or "artifact",
        "artifact_path": _sanitize_text(artifact_path) or "",
        "markdown_content": _sanitize_text(markdown_content) or "",
        "json_content": Json(_sanitize_json_value(json_content or {})),
        "evidence_refs": Json(_sanitize_json_value(evidence_refs or [])),
    }
    with _connect() as conn:
        row = conn.execute(sql, params).fetchone()
    return dict(row) if row else {
        "artifact_id": str(artifact_id),
        "task_id": str(task_id),
        "artifact_type": str(artifact_type),
        "title": str(title),
        "artifact_path": str(artifact_path),
    }


def list_artifacts(task_id: str, limit: int = 100) -> List[Dict[str, Any]]:
    ensure_schema()
    sql = """
    SELECT
      artifact_id::text AS artifact_id,
      task_id,
      session_id::text AS session_id,
      worker_run_id::text AS worker_run_id,
      artifact_type,
      title,
      artifact_path,
      markdown_content,
      json_content,
      evidence_refs,
      created_at::text AS created_at
    FROM research_artifacts
    WHERE task_id = %(task_id)s
    ORDER BY created_at DESC
    LIMIT %(limit)s
    """
    with _connect() as conn:
        rows = conn.execute(sql, {"task_id": str(task_id), "limit": int(limit)}).fetchall()
    return [dict(row) for row in rows]


def get_artifact(artifact_id: str) -> Optional[Dict[str, Any]]:
    ensure_schema()
    sql = """
    SELECT
      artifact_id::text AS artifact_id,
      task_id,
      session_id::text AS session_id,
      worker_run_id::text AS worker_run_id,
      artifact_type,
      title,
      artifact_path,
      markdown_content,
      json_content,
      evidence_refs,
      created_at::text AS created_at
    FROM research_artifacts
    WHERE artifact_id = %(artifact_id)s
    """
    with _connect() as conn:
        row = conn.execute(sql, {"artifact_id": uuid.UUID(str(artifact_id))}).fetchone()
    return dict(row) if row else None


def finish_session(session_id: str, *, status: str = "completed", summary_snapshot: str | None = None) -> None:
    ensure_schema()
    sql = """
    UPDATE research_task_sessions
    SET status = %(status)s,
        summary_snapshot = COALESCE(%(summary_snapshot)s, summary_snapshot),
        finished_at = now()
    WHERE session_id = %(session_id)s
    """
    with _connect() as conn:
        conn.execute(
            sql,
            {
                "session_id": uuid.UUID(str(session_id)),
                "status": _sanitize_text(status) or "completed",
                "summary_snapshot": _sanitize_text(summary_snapshot),
            },
        )


def list_events(task_id: str, *, after_seq: int = 0, limit: int = 100) -> List[Dict[str, Any]]:
    ensure_schema()
    sql = """
    SELECT
      event_id::text AS event_id,
      task_id,
      session_id::text AS session_id,
      seq,
      event_type,
      payload,
      created_at::text AS created_at
    FROM research_task_events
    WHERE task_id = %(task_id)s
      AND seq > %(after_seq)s
    ORDER BY seq ASC
    LIMIT %(limit)s
    """
    with _connect() as conn:
        rows = conn.execute(
            sql,
            {"task_id": str(task_id), "after_seq": int(after_seq), "limit": int(limit)},
        ).fetchall()
        return [dict(row) for row in rows]


def _fetch_task_row(task_id: str) -> Optional[Dict[str, Any]]:
    sql = """
    SELECT
      task_id,
      title,
      root_query,
      status,
      summary,
      final_report,
      last_session_id::text AS last_session_id,
      metadata,
      created_at::text AS created_at,
      updated_at::text AS updated_at
    FROM research_tasks
    WHERE task_id = %(task_id)s
    """
    with _connect() as conn:
        row = conn.execute(sql, {"task_id": str(task_id)}).fetchone()
        return dict(row) if row else None


def list_tasks(limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
    ensure_schema()
    sql = """
    SELECT
      task_id,
      title,
      root_query,
      status,
      summary,
      final_report,
      last_session_id::text AS last_session_id,
      created_at::text AS created_at,
      updated_at::text AS updated_at
    FROM research_tasks
    ORDER BY updated_at DESC
    LIMIT %(limit)s OFFSET %(offset)s
    """
    with _connect() as conn:
        rows = conn.execute(sql, {"limit": int(limit), "offset": int(offset)}).fetchall()
        return [dict(row) for row in rows]


def get_task_detail(task_id: str) -> Optional[Dict[str, Any]]:
    ensure_schema()
    task = _fetch_task_row(task_id)
    if not task:
        return None

    with _connect() as conn:
        messages = conn.execute(
            """
            SELECT
              message_id::text AS message_id,
              task_id,
              session_id::text AS session_id,
              turn_index,
              role,
              content,
              metadata,
              created_at::text AS created_at
            FROM research_task_messages
            WHERE task_id = %(task_id)s
            ORDER BY turn_index ASC, created_at ASC
            """,
            {"task_id": str(task_id)},
        ).fetchall()
        events = conn.execute(
            """
            SELECT
              event_id::text AS event_id,
              task_id,
              session_id::text AS session_id,
              seq,
              event_type,
              payload,
              created_at::text AS created_at
            FROM research_task_events
            WHERE task_id = %(task_id)s
            ORDER BY seq ASC
            """,
            {"task_id": str(task_id)},
        ).fetchall()
        worker_runs = conn.execute(
            """
            SELECT
              worker_run_id::text AS worker_run_id,
              task_id,
              session_id::text AS session_id,
              worker_name,
              sub_query,
              tools,
              reflection,
              compact,
              status,
              confidence,
              created_at::text AS created_at
            FROM research_worker_runs
            WHERE task_id = %(task_id)s
            ORDER BY created_at ASC
            """,
            {"task_id": str(task_id)},
        ).fetchall()
        sessions = conn.execute(
            """
            SELECT
              session_id::text AS session_id,
              task_id,
              title,
              root_query,
              summary_snapshot,
              status,
              metadata,
              created_at::text AS created_at,
              finished_at::text AS finished_at
            FROM research_task_sessions
            WHERE task_id = %(task_id)s
            ORDER BY created_at ASC
            """,
            {"task_id": str(task_id)},
        ).fetchall()
        artifacts = conn.execute(
            """
            SELECT
              artifact_id::text AS artifact_id,
              task_id,
              session_id::text AS session_id,
              worker_run_id::text AS worker_run_id,
              artifact_type,
              title,
              artifact_path,
              markdown_content,
              json_content,
              evidence_refs,
              created_at::text AS created_at
            FROM research_artifacts
            WHERE task_id = %(task_id)s
            ORDER BY created_at ASC
            """,
            {"task_id": str(task_id)},
        ).fetchall()

    return {
        "task": task,
        "sessions": [dict(row) for row in sessions],
        "messages": [dict(row) for row in messages],
        "events": [dict(row) for row in events],
        "worker_runs": [dict(row) for row in worker_runs],
        "artifacts": [dict(row) for row in artifacts],
    }


def get_task_memory(task_id: str, *, max_messages: int = 12) -> Dict[str, Any]:
    ensure_schema()
    task = _fetch_task_row(task_id)
    if not task:
        return {"task": None, "messages": [], "worker_runs": []}

    with _connect() as conn:
        messages = conn.execute(
            """
            SELECT
              role,
              content,
              created_at::text AS created_at
            FROM research_task_messages
            WHERE task_id = %(task_id)s
            ORDER BY turn_index DESC, created_at DESC
            LIMIT %(limit)s
            """,
            {"task_id": str(task_id), "limit": int(max_messages)},
        ).fetchall()
        worker_runs = conn.execute(
            """
            SELECT
              worker_name,
              sub_query,
              reflection,
              compact,
              status,
              confidence,
              created_at::text AS created_at
            FROM research_worker_runs
            WHERE task_id = %(task_id)s
            ORDER BY created_at DESC
            LIMIT 10
            """,
            {"task_id": str(task_id)},
        ).fetchall()

    return {
        "task": task,
        "messages": [dict(row) for row in reversed(messages)],
        "worker_runs": [dict(row) for row in worker_runs],
    }
