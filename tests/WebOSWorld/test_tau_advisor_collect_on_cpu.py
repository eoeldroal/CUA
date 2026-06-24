import json
from types import SimpleNamespace

from PIL import Image

from WebOSWorld.tau.advisor_collect import (
    AdvisorCallPolicy,
    AdvisorDistilledTauCollector,
    build_qwen_advice_messages,
)


def _image(color: str) -> Image.Image:
    return Image.new("RGB", (10, 10), color=color)


class _FakeQwenClient:
    def __init__(self):
        self.requests = []
        self._responses = [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I will select the first visible header area.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "computer_use",
                            "arguments": {"action": "left_click", "coordinate": [10, 10]},
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I will refine the selection before applying the requested state.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "computer_use",
                            "arguments": {"action": "left_click", "coordinate": [20, 20]},
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I will click the middle of the sheet and then decide.",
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
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "The header cells are in the top-left area, so I should select the first header cell.",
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
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "The header is selected, so the requested state is complete.",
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


class _FakeAdvisorClient:
    def __init__(self):
        self.requests = []

    def advise(self, *, task_id, instruction, trajectory_messages, trajectory_actions, observations, qwen_draft):
        self.requests.append(
            {
                "task_id": task_id,
                "instruction": instruction,
                "trajectory_messages": trajectory_messages,
                "trajectory_actions": trajectory_actions,
                "observations": observations,
                "qwen_draft": qwen_draft,
            }
        )
        return "Do not click the center of the sheet. Use the screenshot and choose a precise header cell."


class _FakeWebGymClient:
    def __init__(self):
        self.actions = []

    async def start(self, *, request_id, task_id, include_a11y):
        return SimpleNamespace(
            session_id=request_id,
            task_id=task_id,
            status="ok",
            text="Spreadsheet is open.",
            image=_image("white"),
        )

    async def action(self, *, request_id, task_id, include_a11y, actions):
        self.actions.append([action.model_dump(exclude_none=True) for action in actions])
        return SimpleNamespace(
            session_id=request_id,
            task_id=task_id,
            status="ok",
            text="Header cell is selected.",
            image=_image("blue"),
            error_type=None,
            message=None,
        )

    async def reward(self, *, request_id, task_id):
        return 1.0


def _tool_schemas():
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


def test_advisor_call_policy_defaults_to_first_turn_three_then_every_five():
    policy = AdvisorCallPolicy()

    called_turns = [turn for turn in range(1, 37) if policy.should_call(turn)]

    assert called_turns == [3, 8, 13, 18, 23, 28, 33]


def test_qwen_advice_messages_pass_private_correction_without_reviewer_metadata():
    messages = build_qwen_advice_messages(
        api_messages=[{"role": "system", "content": "Use tools."}],
        qwen_draft={
            "role": "assistant",
            "content": "",
            "reasoning_content": "I will click the center.",
            "tool_calls": [
                {
                    "function": {
                        "name": "computer_use",
                        "arguments": {"action": "left_click", "coordinate": [500, 500]},
                    }
                }
            ],
        },
        advisor_advice="Use the visible header, not the center of the page.",
        image_data_url="data:image/png;base64,AAAA",
    )

    retry_payload = json.dumps(messages[-1], ensure_ascii=False)
    assert "Private correction notes" in retry_payload
    assert "Use the visible header" in retry_payload
    assert "I will click the center" in retry_payload
    assert "Reviewer advice" not in retry_payload
    assert "reviewer" not in retry_payload.lower()
    assert "advisor" not in retry_payload.lower()
    assert "tau_messages" not in retry_payload
    assert "trainable" not in retry_payload


def test_advisor_distilled_collector_uses_scheduled_advisor_and_keeps_trace_separate():
    qwen_client = _FakeQwenClient()
    advisor_client = _FakeAdvisorClient()
    webgym_client = _FakeWebGymClient()
    collector = AdvisorDistilledTauCollector(
        qwen_client=qwen_client,
        advisor_client=advisor_client,
        webgym_client=webgym_client,
        system_prompt="Use tools.",
        teacher_guidance="Teacher-only precision guidance.",
        tool_schemas=_tool_schemas(),
        max_turns=4,
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
    )

    result = collector.collect_task_sync(
        prompt_uid="spreadsheet-advisor-1",
        task_id="spreadsheet_bold_header_1_2",
        instruction="Bold the header row.",
        request_id=123,
    )

    trajectory = result.trajectory
    serialized_tau = json.dumps(trajectory.tau_messages, ensure_ascii=False)

    assert trajectory.reward == 1.0
    assert trajectory.terminated is True
    assert trajectory.actions == [
        [{"action_type": "CLICK", "coordinate": [10, 10], "button": "left"}],
        [{"action_type": "CLICK", "coordinate": [20, 20], "button": "left"}],
        [{"action_type": "CLICK", "coordinate": [70, 139], "button": "left"}],
        [{"action_type": "DONE"}],
    ]
    assert webgym_client.actions[2] == [
        {"action_type": "CLICK", "x": 1, "y": 1, "button": "left", "num_clicks": 1}
    ]

    assert len(qwen_client.requests) == 5
    assert len(advisor_client.requests) == 1
    assert len(result.advisor_traces) == 1
    assert result.advisor_traces[0].turn_index == 3
    assert result.advisor_traces[0].qwen_draft["tool_calls"][0]["function"]["arguments"] == {
        "action": "left_click",
        "coordinate": [500, 500],
    }
    assert result.advisor_traces[0].qwen_final["tool_calls"][0]["function"]["arguments"] == {
        "action": "left_click",
        "coordinate": [70, 139],
    }
    assert result.advisor_traces[0].advisor_advice.startswith("Do not click the center")

    first_advisor_request = advisor_client.requests[0]
    assert len(first_advisor_request["observations"]) == 3
    assert first_advisor_request["observations"][0]["observation_text"] == "Spreadsheet is open."
    advisor_transcript = json.dumps(first_advisor_request["trajectory_messages"], ensure_ascii=False)
    assert first_advisor_request["trajectory_actions"] == [
        [{"action_type": "CLICK", "coordinate": [10, 10], "button": "left"}],
        [{"action_type": "CLICK", "coordinate": [20, 20], "button": "left"}],
    ]
    assert "I will select the first visible header area" in advisor_transcript
    assert "I will refine the selection" in advisor_transcript
    assert "Header cell is selected." in first_advisor_request["observations"][2]["observation_text"]

    assistant_messages = [message for message in trajectory.tau_messages if message["role"] == "assistant"]
    assert "tool_calls" not in assistant_messages[0]
    assert "<function=computer_use>" in assistant_messages[0]["content"]
    assert "<parameter=action>\nleft_click\n</parameter>" in assistant_messages[0]["content"]
    assert "<parameter=coordinate>\n[10, 10]\n</parameter>" in assistant_messages[0]["content"]
    assert "tool_calls" not in assistant_messages[1]
    assert "<parameter=action>\nleft_click\n</parameter>" in assistant_messages[1]["content"]
    assert "<parameter=coordinate>\n[20, 20]\n</parameter>" in assistant_messages[1]["content"]
    assert assistant_messages[2]["reasoning_content"].startswith("The header cells are in the top-left")
    assert "<tool_call>" not in assistant_messages[2]["reasoning_content"]
    assert "tool_calls" not in assistant_messages[2]
    assert "<parameter=action>\nleft_click\n</parameter>" in assistant_messages[2]["content"]
    assert "<parameter=coordinate>\n[70, 139]\n</parameter>" in assistant_messages[2]["content"]
    assert "I will click the middle" not in serialized_tau
    assert "Do not click the center" not in serialized_tau
    assert "Reviewer advice" not in serialized_tau
    assert "Teacher-only precision guidance." not in serialized_tau
    assert trajectory.tau_messages[0] == {"role": "system", "content": "Use tools."}
    assert qwen_client.requests[0]["messages"][0]["content"] == "Use tools.\n\nTeacher-only precision guidance."

    retry_request = qwen_client.requests[3]
    assert retry_request["messages"][-1]["role"] == "user"
    retry_payload = json.dumps(retry_request["messages"][-1], ensure_ascii=False)
    assert "Private correction notes" in retry_payload
    assert "I will click the middle" in retry_payload
    assert "Do not click the center" in retry_payload
    assert "Reviewer advice" not in retry_payload
    assert "reviewer" not in retry_payload.lower()
    assert "advisor" not in retry_payload.lower()

    final_history_request = qwen_client.requests[4]
    assert "reasoning_content" not in final_history_request["messages"][2]
