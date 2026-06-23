from types import SimpleNamespace
import sys

import pytest

from WebOSWorld.tau.advisor_client import (
    AnthropicAdvisorClient,
    load_anthropic_api_key,
)


def test_load_anthropic_api_key_reads_env_without_touching_qwen_keys(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "DASHSCOPE_API_KEY=dashscope-key",
                "ANTHROPIC_API_KEY=anthropic-file-key",
            ]
        ),
        encoding="utf-8",
    )

    assert load_anthropic_api_key(env_file=env_file, environ={}) == "anthropic-file-key"
    assert (
        load_anthropic_api_key(env_file=env_file, environ={"ANTHROPIC_API_KEY": "anthropic-env-key"})
        == "anthropic-env-key"
    )


def test_anthropic_advisor_client_sends_full_trajectory_and_returns_free_form_advice(monkeypatch):
    calls = []

    class _FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                content=[
                    SimpleNamespace(type="thinking", thinking="The draft action is risky."),
                    SimpleNamespace(type="text", text="Select the visible header cell instead of clicking the center."),
                ],
                usage=SimpleNamespace(input_tokens=100, output_tokens=50),
            )

    class _FakeAnthropic:
        def __init__(self, **kwargs):
            self.messages = _FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=_FakeAnthropic))

    client = AnthropicAdvisorClient(api_key="test-key", model="claude-opus-4-8", timeout=180.0)
    advice = client.advise(
        task_id="spreadsheet_bold_header_1_2",
        instruction="Bold the header row.",
        trajectory_messages=[
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Bold the header row."},
            {"role": "tool", "content": [{"type": "text", "text": "Spreadsheet is open."}]},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I clicked the first header cell.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "computer_use",
                            "arguments": {"action": "left_click", "coordinate": [70, 139]},
                        },
                    }
                ],
            },
        ],
        trajectory_actions=[[{"action_type": "CLICK", "coordinate": [70, 139]}]],
        observations=[
            {"turn_index": 0, "observation_text": "Spreadsheet is open.", "image_data_url": "data:image/png;base64,AAAA"},
            {"turn_index": 1, "observation_text": "Header cell is selected.", "image_data_url": "data:image/png;base64,BBBB"},
        ],
        qwen_draft={
            "role": "assistant",
            "content": "",
            "reasoning_content": "I will click the middle.",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "computer_use",
                        "arguments": {"action": "left_click", "coordinate": [500, 500]},
                    },
                }
            ],
        },
    )

    assert advice == "Select the visible header cell instead of clicking the center."
    assert calls[0]["model"] == "claude-opus-4-8"
    assert calls[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert calls[0]["output_config"] == {"effort": "high"}
    assert "ADVISE_ACTION" not in calls[0]["system"]
    assert "verdict" not in calls[0]["system"]
    assert "tools" not in calls[0]
    assert "tool_choice" not in calls[0]
    content = calls[0]["messages"][0]["content"]
    transcript = content[0]["text"]
    assert "I clicked the first header cell." in transcript
    assert '"name": "computer_use"' in transcript
    assert '"action": "left_click"' in transcript
    assert "Header cell is selected." in transcript
    assert "I will click the middle." in transcript
    assert content[1] == {"type": "text", "text": "Observation screenshot for turn 0:"}
    assert content[2] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
    }
    assert content[3] == {"type": "text", "text": "Observation screenshot for turn 1:"}
    assert content[4] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "BBBB"},
    }


def test_anthropic_advisor_client_fails_closed_on_truncated_advice(monkeypatch):
    class _FakeMessages:
        def create(self, **kwargs):
            return SimpleNamespace(
                stop_reason="max_tokens",
                content=[
                    SimpleNamespace(type="text", text="Click the target cell at ro"),
                ],
            )

    class _FakeAnthropic:
        def __init__(self, **kwargs):
            self.messages = _FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=_FakeAnthropic))

    client = AnthropicAdvisorClient(api_key="test-key", model="claude-opus-4-8", timeout=180.0)

    with pytest.raises(ValueError, match="truncated"):
        client.advise(
            task_id="spreadsheet_profit_margin",
            instruction="Calculate profit margin.",
            trajectory_messages=[],
            trajectory_actions=[],
            observations=[],
            qwen_draft={"role": "assistant", "tool_calls": []},
        )
