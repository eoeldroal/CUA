import json

from WebOSWorld.tau.advisor_collect import AdvisorDistilledTauResult, AdvisorTurnTrace
from WebOSWorld.tau.advisor_bulk_collect import build_advisor_collect_one_task
from WebOSWorld.tau.tau_collect import WebGymTauTrajectory


def _trajectory(task_id: str) -> WebGymTauTrajectory:
    return WebGymTauTrajectory(
        prompt_uid=f"advisor_tau_{task_id}",
        task_id=task_id,
        instruction="do it",
        request_id=123,
        tau_messages=[
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "do it"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Qwen final reasoning.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}},
                    }
                ],
            },
        ],
        reward=1.0,
        terminated=True,
        termination_reason="model_done",
    )


def test_build_advisor_collect_one_task_uses_separate_qwen_and_anthropic_clients(monkeypatch, tmp_path):
    captured = {}

    class _FakeQwenClient:
        def __init__(self, **kwargs):
            captured["qwen_kwargs"] = kwargs

    class _FakeAdvisorClient:
        def __init__(self, **kwargs):
            captured["advisor_kwargs"] = kwargs

    class _FakeWebGymClient:
        def __init__(self, **kwargs):
            captured["webgym_kwargs"] = kwargs

    class _FakeCollector:
        def __init__(self, **kwargs):
            captured["collector_kwargs"] = kwargs

        def collect_task_sync(self, **kwargs):
            captured["collect_kwargs"] = kwargs
            return AdvisorDistilledTauResult(
                trajectory=_trajectory(kwargs["task_id"]),
                advisor_traces=[
                    AdvisorTurnTrace(
                        turn_index=1,
                        qwen_draft={"tool_calls": []},
                        advisor_advice="click the target cell",
                        qwen_final={
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "computer_use",
                                        "arguments": {"action": "terminate", "status": "success"},
                                    }
                                }
                            ]
                        },
                    )
                ],
            )

    monkeypatch.setattr("WebOSWorld.tau.advisor_bulk_collect.TauTeacherClient", _FakeQwenClient)
    monkeypatch.setattr("WebOSWorld.tau.advisor_bulk_collect.AnthropicAdvisorClient", _FakeAdvisorClient)
    monkeypatch.setattr("WebOSWorld.tau.advisor_bulk_collect.WebOsGymClient", _FakeWebGymClient)
    monkeypatch.setattr("WebOSWorld.tau.advisor_bulk_collect.AdvisorDistilledTauCollector", _FakeCollector)

    collect_one = build_advisor_collect_one_task(
        qwen_provider="dashscope",
        qwen_api_key="qwen-key",
        qwen_base_url="https://qwen.example/v1",
        qwen_model="qwen3.7-plus",
        qwen_timeout=600.0,
        advisor_api_key="anthropic-key",
        advisor_model="claude-opus-4-8",
        advisor_timeout=300.0,
        advisor_max_tokens=2048,
        webgym_base_url="http://127.0.0.1:18000",
        system_prompt="Use tools.",
        tool_schemas=[],
        teacher_guidance="Teacher-only guidance.",
        max_turns=36,
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
        include_a11y=False,
        prompt_uid_prefix="advisor_tau",
        advisor_first_turn=3,
        advisor_interval=5,
    )

    trajectory = collect_one({"task_id": "task_advisor", "instruction": "do it"}, tmp_path / "task_advisor")

    assert trajectory.task_id == "task_advisor"
    assert captured["qwen_kwargs"] == {
        "provider": "dashscope",
        "api_key": "qwen-key",
        "base_url": "https://qwen.example/v1",
        "model": "qwen3.7-plus",
        "timeout": 600.0,
    }
    assert captured["advisor_kwargs"]["api_key"] == "anthropic-key"
    assert captured["advisor_kwargs"]["model"] == "claude-opus-4-8"
    assert captured["collector_kwargs"]["qwen_client"].__class__ is _FakeQwenClient
    assert captured["collector_kwargs"]["advisor_client"].__class__ is _FakeAdvisorClient
    assert captured["collector_kwargs"]["teacher_guidance"] == "Teacher-only guidance."
    assert captured["collector_kwargs"]["temperature"] == 0.6
    assert captured["collector_kwargs"]["advisor_first_turn"] == 3
    assert captured["collector_kwargs"]["advisor_interval"] == 5
    assert captured["collect_kwargs"]["prompt_uid"] == "advisor_tau_task_advisor"

    trace_path = tmp_path / "task_advisor" / "advisor_trace.jsonl"
    trace_rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert trace_rows[0]["advisor_advice"] == "click the target cell"
