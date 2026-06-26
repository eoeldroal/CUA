import json


def _write_summary(path, **fields):
    path.parent.mkdir(parents=True)
    payload = {
        "task_id": fields.pop("task_id", "task-a"),
        "sample_uid": fields.pop("sample_uid", "index_1"),
        "global_step": fields.pop("global_step", 10),
        "session_id": fields.pop("session_id", 1),
        "reward_score": fields.pop("reward_score", 0.0),
        "termination_reason": fields.pop("termination_reason", "model_done"),
        "num_turns": fields.pop("num_turns", 4),
        "executed_action_count": fields.pop("executed_action_count", 2),
        "attempted_tool_call_count": fields.pop("attempted_tool_call_count", 2),
        "valid_tool_call_count": fields.pop("valid_tool_call_count", 2),
        "completed": fields.pop("completed", True),
        "has_reward": fields.pop("has_reward", True),
        "fatal_error": fields.pop("fatal_error", None),
    }
    payload.update(fields)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_hpt_trajectory_group_summary_reports_group_stragglers(tmp_path):
    from WebOSWorld.diagnostics.summarize_hpt_trajectory_groups import summarize_hpt_trajectory_groups

    _write_summary(
        tmp_path / "step_1" / "task-a___index_1___111" / "summary.json",
        session_id=111,
        num_turns=4,
        executed_action_count=2,
        reward_score=1.0,
        termination_reason="model_done",
    )
    _write_summary(
        tmp_path / "step_1" / "task-a___index_1___222" / "summary.json",
        session_id=222,
        num_turns=30,
        executed_action_count=15,
        reward_score=0.0,
        termination_reason="tool_response_budget_exhausted",
    )
    _write_summary(
        tmp_path / "step_2" / "task-b___index_2___333" / "summary.json",
        task_id="task-b",
        sample_uid="index_2",
        session_id=333,
        num_turns=10,
        executed_action_count=5,
        reward_score=0.0,
        termination_reason="system_stop",
    )

    summary = summarize_hpt_trajectory_groups(tmp_path)

    assert summary["summary_files"] == 3
    assert summary["groups"] == 2
    assert summary["group_size_counts"] == {1: 1, 2: 1}
    assert summary["termination_counts"] == {
        "model_done": 1,
        "tool_response_budget_exhausted": 1,
        "system_stop": 1,
    }
    assert summary["num_turns"]["p50"] == 10.0
    assert summary["num_turns"]["max"] == 30.0
    assert summary["group_turn_gap"]["max"] == 26.0
    assert summary["group_max_turns"]["p50"] == 20.0
    assert summary["tool_budget_exhausted_groups"] == 1
