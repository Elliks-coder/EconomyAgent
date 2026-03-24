from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from app.core.config import settings
from app.research.store import upsert_artifact_metadata, upsert_task

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_text(value: str) -> str:
    return str(value or "").replace("\x00", "")


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("-", _sanitize_text(value).strip()).strip("-")
    return slug[:80] or "artifact"


def _artifact_root() -> Path:
    root = Path(settings.RESEARCH_ARTIFACTS_DIR)
    if not root.is_absolute():
        backend_root = Path(__file__).resolve().parents[2]
        root = backend_root / root
    return root


def _artifact_path(*, task_id: str, artifact_type: str, title: str, artifact_id: str) -> Path:
    safe_type = _slugify(artifact_type or "artifact")
    safe_title = _slugify(title or artifact_type or "artifact")
    return _artifact_root() / str(task_id) / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{safe_type}_{artifact_id[:8]}_{safe_title}.md"


def write_markdown_artifact(
    *,
    task_id: str,
    session_id: str | None = None,
    worker_run_id: str | None = None,
    artifact_type: str,
    title: str,
    markdown_content: str,
    json_content: Mapping[str, Any] | None = None,
    evidence_refs: list[str] | None = None,
) -> dict[str, Any]:
    upsert_task(task_id=task_id)

    artifact_id = str(uuid.uuid4())
    path = _artifact_path(
        task_id=task_id,
        artifact_type=artifact_type,
        title=title,
        artifact_id=artifact_id,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized_markdown = _sanitize_text(markdown_content)
    path.write_text(sanitized_markdown, encoding="utf-8")

    return upsert_artifact_metadata(
        artifact_id=artifact_id,
        task_id=task_id,
        session_id=session_id,
        worker_run_id=worker_run_id,
        artifact_type=artifact_type,
        title=_sanitize_text(title),
        artifact_path=str(path),
        markdown_content=sanitized_markdown,
        json_content=dict(json_content or {}),
        evidence_refs=list(evidence_refs or []),
    )


def register_file_artifact(
    *,
    task_id: str,
    artifact_path: str,
    artifact_type: str,
    title: str | None = None,
    session_id: str | None = None,
    worker_run_id: str | None = None,
    json_content: Mapping[str, Any] | None = None,
    evidence_refs: list[str] | None = None,
) -> dict[str, Any]:
    upsert_task(task_id=task_id)

    artifact_id = str(uuid.uuid4())
    path = Path(_sanitize_text(artifact_path))
    resolved_title = _sanitize_text(title or path.name or artifact_type or "artifact").strip() or "artifact"

    return upsert_artifact_metadata(
        artifact_id=artifact_id,
        task_id=task_id,
        session_id=session_id,
        worker_run_id=worker_run_id,
        artifact_type=_sanitize_text(artifact_type),
        title=resolved_title,
        artifact_path=str(path.resolve()),
        markdown_content="",
        json_content=dict(json_content or {}),
        evidence_refs=list(evidence_refs or []),
    )
