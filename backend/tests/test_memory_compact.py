from __future__ import annotations


def test_incremental_compact_merges_previous_state_and_current_context():
    from app.research import compact

    captured = {}

    class FakeLLM:
        def invoke(self, prompt):
            captured["prompt"] = prompt
            return {
                "task_goal": "研究比亚迪2025年战略布局",
                "progress": ["已读取工作记忆", "已检索最新公告"],
                "next_steps": ["继续核查海外市场"],
                "open_questions": [],
            }

    previous = {
        "task_goal": "研究比亚迪2025年战略布局",
        "done_condition": "输出可追溯报告",
        "constraints": ["只看A股公告"],
        "confirmed_facts": ["任务已启动"],
        "assumptions": [],
        "decisions": ["先从公告冷启动"],
        "failed_attempts": [],
        "open_questions": ["是否需要海外市场"],
        "progress": ["已完成初步拆解"],
        "next_steps": ["查询公告"],
        "artifacts": ["worker-1.md"],
        "evidence_refs": ["source-1"],
    }
    context_window = {
        "recent_turns": [{"role": "user", "content": "继续分析"}],
        "recent_errors": [{"message": "timeout"}],
        "current_plan": {"worker_count": 2},
    }

    result = compact.incremental_compact(
        previous_compact=previous,
        current_context_window=context_window,
        llm=FakeLLM(),
    )

    assert "Previous compact" in captured["prompt"]
    assert "Current context window" in captured["prompt"]
    assert "已完成初步拆解" in captured["prompt"]
    assert "timeout" in captured["prompt"]
    assert result["done_condition"] == "输出可追溯报告"
    assert result["confirmed_facts"] == ["任务已启动"]
    assert result["progress"] == ["已完成初步拆解", "已读取工作记忆", "已检索最新公告"]
    assert result["next_steps"] == ["查询公告", "继续核查海外市场"]
    assert result["open_questions"] == []
