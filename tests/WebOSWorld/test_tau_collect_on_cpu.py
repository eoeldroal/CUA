from types import SimpleNamespace

import pytest
from PIL import Image

from WebOSWorld.tau.tau_collect import (
    WebGymTauCollector,
    image_to_data_url,
    tau_tool_observation_message,
)
from WebOSWorld.tau.runtime import computer_use_tool_calls_to_server_actions


def _image(color: str) -> Image.Image:
    return Image.new("RGB", (10, 10), color=color)


def test_image_to_data_url_and_tau_tool_observation_use_hpt_message_shape():
    data_url = image_to_data_url(_image("white"))

    assert data_url.startswith("data:image/png;base64,")
    assert tau_tool_observation_message("Observe.", data_url) == {
        "role": "tool",
        "content": [
            {"type": "image", "image": data_url},
            {"type": "text", "text": "Observe."},
        ],
    }


def _computer_use_schema():
    return [
        {
            "type": "function",
            "function": {
                "name": "computer_use",
                "description": "A100-style computer-use action interface.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "key",
                                "type",
                                "mouse_move",
                                "left_click",
                                "left_click_drag",
                                "right_click",
                                "middle_click",
                                "double_click",
                                "triple_click",
                                "scroll",
                                "hscroll",
                                "wait",
                                "terminate",
                                "answer",
                            ],
                        },
                        "keys": {"type": "array"},
                        "text": {"type": "string"},
                        "coordinate": {"type": "array"},
                        "pixels": {"type": "number"},
                        "time": {"type": "number"},
                        "status": {"type": "string", "enum": ["success", "failure"]},
                    },
                    "required": ["action"],
                },
            },
        }
    ]


def test_computer_use_tool_calls_to_server_actions_maps_active_harness_calls():
    server_actions, raw_payloads, _, _ = computer_use_tool_calls_to_server_actions(
        [
            {
                "type": "function",
                "function": {
                    "name": "computer_use",
                    "arguments": {"action": "left_click", "coordinate": [531, 582]},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "computer_use",
                    "arguments": {"action": "key", "keys": ["ctrl", "c"]},
                },
            },
        ],
        screen_width=1000,
        screen_height=1000,
    )

    assert raw_payloads == [
        {"action_type": "CLICK", "coordinate": [531, 582], "button": "left"},
        {"action_type": "HOTKEY", "keys": ["ctrl", "c"]},
    ]
    assert [action.model_dump(exclude_none=True) for action in server_actions] == [
        {"action_type": "CLICK", "x": 531, "y": 582, "button": "left", "num_clicks": 1},
        {"action_type": "HOTKEY", "keys": ["Control", "C"]},
    ]


def test_tau_collection_rejects_legacy_action_named_tool_calls():
    with pytest.raises(ValueError, match="only accepts computer_use"):
        computer_use_tool_calls_to_server_actions(
            [
                {
                    "type": "function",
                    "function": {"name": "CLICK", "arguments": {"coordinate": [531, 582]}},
                }
            ],
            screen_width=1000,
            screen_height=1000,
        )


class _FakeQwenClient:
    def __init__(self):
        self.requests = []
        self._responses = [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "The second paragraph should be centered, so I will click the relevant control.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "computer_use",
                            "arguments": {"action": "left_click", "coordinate": [510, 120]},
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "The UI now matches the requested state.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "computer_use",
                            "arguments": {"action": "terminate", "status": "success"},
                        },
                    }
                ],
            },
        ]

    def complete(self, *, messages, tools, temperature, top_p, max_tokens):
        self.requests.append(
            {
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
        )
        return self._responses.pop(0), SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls")])


class _FakeWebGymClient:
    def __init__(self):
        self.actions = []

    async def start(self, *, request_id, task_id, include_a11y):
        return SimpleNamespace(
            session_id=request_id,
            task_id=task_id,
            status="ok",
            text="",
            image=_image("white"),
        )

    async def action(self, *, request_id, task_id, include_a11y, actions):
        self.actions.append([action.model_dump(exclude_none=True) for action in actions])
        return SimpleNamespace(
            session_id=request_id,
            task_id=task_id,
            status="ok",
            text="",
            image=_image("blue"),
            error_type=None,
            message=None,
        )

    async def reward(self, *, request_id, task_id):
        return 1.0


def test_collector_builds_tau_messages_from_realistic_start_action_reward_flow():
    qwen_client = _FakeQwenClient()
    webgym_client = _FakeWebGymClient()
    collector = WebGymTauCollector(
        qwen_client=qwen_client,
        webgym_client=webgym_client,
        system_prompt="Use tools.",
        tool_schemas=_computer_use_schema(),
        max_turns=2,
    )

    result = collector.collect_task_sync(
        prompt_uid="word-1-2",
        task_id="word_align_four_paragraphs_differently_1_2",
        instruction="Center-align the second paragraph.",
        request_id=123,
    )

    assert result.reward == 1.0
    assert result.terminated is True
    assert result.actions == [
        [{"action_type": "CLICK", "coordinate": [510, 120], "button": "left"}],
        [{"action_type": "DONE"}],
    ]
    assert webgym_client.actions == [
        [{"action_type": "CLICK", "x": 5, "y": 1, "button": "left", "num_clicks": 1}],
        [{"action_type": "DONE"}],
    ]
    assert [message["role"] for message in result.tau_messages] == [
        "system",
        "user",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert result.tau_messages[3]["reasoning_content"].startswith("The second paragraph")
    assert "tool_calls" not in result.tau_messages[3]
    assert "<tool_call>" not in result.tau_messages[3]["reasoning_content"]
    assert "<function=computer_use>" in result.tau_messages[3]["content"]
    assert "<parameter=action>\nleft_click\n</parameter>" in result.tau_messages[3]["content"]
    assert "<parameter=coordinate>\n[510, 120]\n</parameter>" in result.tau_messages[3]["content"]
    assert result.tau_messages[4]["content"][0]["type"] == "image"
    assert "tool_calls" not in result.tau_messages[-1]
    assert "<function=computer_use>" in result.tau_messages[-1]["content"]
    assert "<parameter=action>\nterminate\n</parameter>" in result.tau_messages[-1]["content"]
    assert qwen_client.requests[0]["messages"][1]["content"][1]["type"] == "image_url"
    assert qwen_client.requests[1]["messages"][-1]["content"][1]["type"] == "image_url"
    assert "reasoning_content" not in qwen_client.requests[1]["messages"][2]


def test_teacher_guidance_extends_api_system_prompt_without_polluting_tau_messages():
    qwen_client = _FakeQwenClient()
    webgym_client = _FakeWebGymClient()
    collector = WebGymTauCollector(
        qwen_client=qwen_client,
        webgym_client=webgym_client,
        system_prompt="Use tools.",
        teacher_guidance="Teacher-only spreadsheet precision guidance.",
        tool_schemas=_computer_use_schema(),
        max_turns=2,
    )

    result = collector.collect_task_sync(
        prompt_uid="spreadsheet-retry-1",
        task_id="spreadsheet_retry_task",
        instruction="Complete the spreadsheet.",
        request_id=456,
    )

    assert result.tau_messages[0] == {"role": "system", "content": "Use tools."}
    assert qwen_client.requests[0]["messages"][0] == {
        "role": "system",
        "content": "Use tools.\n\nTeacher-only spreadsheet precision guidance.",
    }
    assert qwen_client.requests[1]["messages"][0]["content"].endswith(
        "Teacher-only spreadsheet precision guidance."
    )
