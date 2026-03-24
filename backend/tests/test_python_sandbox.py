from __future__ import annotations

import importlib
import os
import subprocess
from pathlib import Path


def test_run_python_sandbox_executes_code_and_collects_artifacts(tmp_path, monkeypatch):
    os.environ["PYTHON_SANDBOX_ARTIFACTS_DIR"] = str(tmp_path)
    os.environ["PYTHON_SANDBOX_IMAGE"] = "economyagent-python-sandbox:test"

    import app.core.config as config
    import app.tools.python_sandbox as sandbox

    importlib.reload(config)
    importlib.reload(sandbox)

    monkeypatch.setattr(
        sandbox,
        "generate_python_sandbox_code",
        lambda request, *, context_evidence=None, llm=None: "print('hello from sandbox')",
    )

    def fake_run(cmd, check=False, capture_output=True, text=True, timeout=None, encoding=None, errors=None):
        assert encoding == "utf-8"
        assert errors == "replace"
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")

        if cmd[:2] == ["docker", "run"]:
            mount = cmd[cmd.index("-v") + 1]
            host_dir = Path(mount.split(":/workspace")[0])
            output_dir = host_dir / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "chart.txt").write_text("chart ok", encoding="utf-8")
            return subprocess.CompletedProcess(
                cmd,
                0,
                'hello from sandbox\nRESULT_JSON: {"summary":"DCF complete","key_metrics":{"fair_value":123.4},"notes":["used provided evidence"]}\n',
                "",
            )

        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)

    result = sandbox.run_python_sandbox(
        "基于已知营收与利润数据做一个简单DCF并输出图表。",
        context_evidence=[
            {
                "source": "fin_api:BYD",
                "content": "Revenue 777B; net profit 40B",
                "score": 0.9,
                "published_at": "2026-03-18",
            }
        ],
        llm=object(),
    )

    assert result["success"] is True
    assert result["summary"] == "DCF complete"
    assert result["key_metrics"]["fair_value"] == 123.4
    assert any(str(path).endswith("chart.txt") for path in result["artifacts"])
    assert "hello from sandbox" in result["stdout"]
