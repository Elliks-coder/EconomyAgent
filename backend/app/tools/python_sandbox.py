from __future__ import annotations

import json
import mimetypes
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any, Sequence

from app.core.config import settings
from app.core.llm import get_llm

_RESULT_JSON_RE = re.compile(r"RESULT_JSON:\s*(\{.*\})", re.S)
_CODE_FENCE_RE = re.compile(r"^```(?:python)?\s*|\s*```$", re.I | re.M)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _backend_root() -> Path:
    return _repo_root() / "backend"


def _resolve_artifacts_dir() -> Path:
    configured = Path(settings.PYTHON_SANDBOX_ARTIFACTS_DIR)
    if configured.is_absolute():
        return configured
    return _backend_root() / configured


def _strip_code_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub("", str(text or "").strip()).strip()


def _to_text(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        return json.dumps(response, ensure_ascii=False)
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    return str(response)


def build_python_sandbox_prompt(request: str, *, context_evidence: Sequence[dict[str, Any]] | None = None) -> str:
    return f"""
You are a Python financial analysis coder working inside a restricted Docker sandbox.
Write one complete Python script that solves the user's request.

Execution environment:
- The script will run from /workspace
- You may read /workspace/context_evidence.json for prior evidence
- Save generated files under /workspace/output
- Installed libraries include: pandas, numpy, matplotlib, seaborn, plotly, scipy, statsmodels, openpyxl, yfinance
- Network may be disabled, so prefer using the provided context evidence instead of fetching from the web

User request:
{request}

Context evidence:
{json.dumps(list(context_evidence or []), ensure_ascii=False, indent=2)}

Script requirements:
- Create /workspace/output if needed
- Use the evidence when it is relevant
- For charts or tables, save the files under /workspace/output
- Print helpful logs to stdout if needed
- At the end, print one single line starting with RESULT_JSON: followed by a JSON object
- RESULT_JSON schema:
  {{
    "summary": "short summary of what the code computed",
    "key_metrics": {{"metric_name": value}},
    "notes": ["important caveat 1", "important caveat 2"]
  }}

Output rules:
- Return Python code only
- Do not wrap the code in markdown explanations
- Do not return anything except the code
"""


def generate_python_sandbox_code(
    request: str,
    *,
    context_evidence: Sequence[dict[str, Any]] | None = None,
    llm: Any | None = None,
) -> str:
    sandbox_llm = llm or get_llm(temperature=0.0, max_retries=1)
    prompt = build_python_sandbox_prompt(request, context_evidence=context_evidence)
    raw = sandbox_llm.invoke(prompt)
    return _strip_code_fences(_to_text(raw))


def _docker_mount_path(path: Path) -> str:
    return path.resolve().as_posix()


def _ensure_sandbox_image(image: str) -> None:
    try:
        subprocess.run(
            ["docker", "image", "inspect", image],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return
    except subprocess.CalledProcessError:
        pass

    docker_dir = _backend_root() / "docker" / "python_sandbox"
    subprocess.run(
        [
            "docker",
            "build",
            "-t",
            image,
            "-f",
            str(docker_dir / "Dockerfile"),
            str(docker_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _parse_result_json(stdout: str) -> dict[str, Any]:
    match = _RESULT_JSON_RE.search(str(stdout or ""))
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(1))
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _collect_artifacts(work_dir: Path) -> list[str]:
    ignored = {"generated_script.py", "context_evidence.json", "request.txt"}
    artifacts: list[str] = []
    for path in sorted(work_dir.rglob("*")):
        if path.is_file() and path.name not in ignored:
            artifacts.append(str(path.resolve()))
    return artifacts


def _artifact_kind(path: Path, media_type: str) -> str:
    suffix = path.suffix.lower()
    if media_type.startswith("image/"):
        return "chart"
    if suffix in {".csv", ".xlsx", ".xls", ".parquet"}:
        return "table"
    if suffix in {".html", ".htm"}:
        return "html"
    if suffix in {".json"}:
        return "data"
    return "file"


def _build_artifact_details(artifacts: Sequence[str]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for raw_path in artifacts or []:
        path = Path(str(raw_path))
        media_type = str(mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        details.append(
            {
                "path": str(path.resolve()),
                "title": path.name,
                "file_name": path.name,
                "media_type": media_type,
                "artifact_kind": _artifact_kind(path, media_type),
            }
        )
    return details


def run_python_sandbox(
    request: str,
    *,
    context_evidence: Sequence[dict[str, Any]] | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    image = str(settings.PYTHON_SANDBOX_IMAGE or "economyagent-python-sandbox:latest").strip()
    timeout_seconds = int(settings.PYTHON_SANDBOX_TIMEOUT_SECONDS or 90)
    work_root = _resolve_artifacts_dir()
    work_root.mkdir(parents=True, exist_ok=True)
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    work_dir = work_root / run_id
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "output").mkdir(exist_ok=True)

    code = generate_python_sandbox_code(request, context_evidence=context_evidence, llm=llm)
    (work_dir / "generated_script.py").write_text(code, encoding="utf-8")
    (work_dir / "request.txt").write_text(str(request or ""), encoding="utf-8")
    (work_dir / "context_evidence.json").write_text(
        json.dumps(list(context_evidence or []), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    try:
        _ensure_sandbox_image(image)
        command = [
            "docker",
            "run",
            "--rm",
            "--cpus",
            str(settings.PYTHON_SANDBOX_CPUS or "1.0"),
            "--memory",
            str(settings.PYTHON_SANDBOX_MEMORY or "1g"),
        ]
        if not bool(settings.PYTHON_SANDBOX_NETWORK_ENABLED):
            command.extend(["--network", "none"])
        command.extend(
            [
                "-v",
                f"{_docker_mount_path(work_dir)}:/workspace",
                "-w",
                "/workspace",
                image,
                "python",
                "generated_script.py",
            ]
        )
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            encoding="utf-8",
            errors="replace",
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        result_json = _parse_result_json(stdout)
        artifacts = _collect_artifacts(work_dir)
        artifact_details = _build_artifact_details(artifacts)
        summary = str(result_json.get("summary") or "").strip()
        if not summary:
            summary = "Python sandbox execution completed." if completed.returncode == 0 else "Python sandbox execution failed."
        return {
            "run_id": run_id,
            "success": completed.returncode == 0,
            "exit_code": completed.returncode,
            "summary": summary,
            "stdout": stdout,
            "stderr": stderr,
            "artifacts": artifacts,
            "artifact_details": artifact_details,
            "key_metrics": result_json.get("key_metrics") if isinstance(result_json.get("key_metrics"), dict) else {},
            "notes": result_json.get("notes") if isinstance(result_json.get("notes"), list) else [],
            "code": code,
            "work_dir": str(work_dir.resolve()),
        }
    except Exception as exc:
        return {
            "run_id": run_id,
            "success": False,
            "exit_code": -1,
            "summary": "Python sandbox execution failed.",
            "stdout": "",
            "stderr": str(exc),
            "artifacts": _collect_artifacts(work_dir),
            "artifact_details": _build_artifact_details(_collect_artifacts(work_dir)),
            "key_metrics": {},
            "notes": [],
            "code": code,
            "work_dir": str(work_dir.resolve()),
        }


def format_python_sandbox_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    summary = str(result.get("summary") or "").strip()
    key_metrics = result.get("key_metrics") if isinstance(result.get("key_metrics"), dict) else {}
    notes = result.get("notes") if isinstance(result.get("notes"), list) else []
    artifacts = result.get("artifacts") if isinstance(result.get("artifacts"), list) else []
    artifact_details = result.get("artifact_details") if isinstance(result.get("artifact_details"), list) else []
    parts = [summary] if summary else []
    if key_metrics:
        parts.append(f"key_metrics={json.dumps(key_metrics, ensure_ascii=False)}")
    if notes:
        parts.append(f"notes={json.dumps(notes, ensure_ascii=False)}")
    if artifacts:
        parts.append(f"artifacts={json.dumps(artifacts, ensure_ascii=False)}")
    if result.get("stderr"):
        parts.append(f"stderr={result['stderr']}")
    content = "\n".join(parts).strip() or "Python sandbox produced no summary."
    return [
        {
            "content": content,
            "source": f"python_sandbox:{result.get('run_id') or 'run'}",
            "score": 0.88 if result.get("success") else 0.2,
            "published_at": None,
            "artifacts": [
                artifact
                for artifact in artifact_details
                if isinstance(artifact, dict) and str(artifact.get("path") or "").strip()
            ],
        }
    ]
