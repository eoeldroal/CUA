import json
from pathlib import Path

import pytest
import yaml

from verl.experimental.agent_loop.tool_agent_loop import AgentData
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParseError, ToolParser
from verl.experimental.agent_loop.web_osgym_loop_mixin import WebOsGymLoopMixin
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.tools.web_osgym_tool import WebOsGymTool


REPO_ROOT = Path(__file__).resolve().parents[3]
TOOL_CONFIG_PATH = REPO_ROOT / "WebOSWorld/config/tool_config/webgym_rl_tool_config.yaml"
PROMPT_PATH = REPO_ROOT / "WebOSWorld/webgym_rl/system_prompt_webgym_rl_action_named.txt"

COMPUTER_USE_ACTIONS = {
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
}
ACTION_NAMED_TOOLS = {
    "MOVE_TO",
    "CLICK",
    "MOUSE_DOWN",
    "MOUSE_UP",
    "RIGHT_CLICK",
    "DOUBLE_CLICK",
    "DRAG_TO",
    "SCROLL",
    "TYPING",
    "PRESS",
    "KEY_DOWN",
    "KEY_UP",
    "HOTKEY",
    "WAIT",
    "DONE",
    "FAIL",
}


def _computer_use_tool_schema() -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": "computer_use",
                "description": "A100-style computer-use action interface.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": sorted(COMPUTER_USE_ACTIONS)},
                        "keys": {"type": "array", "items": {"type": "string"}},
                        "text": {"type": "string"},
                        "coordinate": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0, "maximum": 999},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "pixels": {"type": "number"},
                        "time": {"type": "number"},
                        "status": {"type": "string", "enum": ["success", "failure"]},
                    },
                    "required": ["action"],
                },
            },
        }
    )


def _instance_state(**overrides):
    state = {
        "task_id": "12345",
        "request_id": 101,
        "include_a11y": False,
        "reward": None,
        "cursor_x": None,
        "cursor_y": None,
        "screen_width": 1000,
        "screen_height": 1000,
    }
    state.update(overrides)
    return state


class _ActionClient:
    def __init__(self):
        self.calls = []

    async def action(self, **kwargs):
        self.calls.append(kwargs)

        class _Response:
            status = "ok"
            text = "next"
            image = None

        return _Response()


def _computer_use_tool() -> WebOsGymTool:
    tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_computer_use_tool_schema())
    tool.client = _ActionClient()
    tool._instance_dict["instance-1"] = _instance_state()
    return tool


def _agent_data(tool: WebOsGymTool) -> AgentData:
    agent_data = AgentData(
        messages=[],
        image_data=[],
        video_data=[],
        metrics={},
        request_id="loop-req",
        tools_kwargs={},
    )
    agent_data._active_tools = {"computer_use": tool}
    agent_data.extra_fields.update(
        {
            "web_osgym_instance_id": "instance-1",
            "web_osgym_task_id": "12345",
            "web_osgym_session_id": 101,
            "web_osgym_include_a11y": False,
        }
    )
    return agent_data


@pytest.mark.asyncio
async def test_qwen3_xml_parser_extracts_computer_use_arguments_from_active_schema():
    class _Tokenizer:
        def decode(self, ids):
            del ids
            return (
                "Action:\n"
                "<tool_call>\n"
                "<function=computer_use>\n"
                "<parameter=action>\n"
                "left_click\n"
                "</parameter>\n"
                "<parameter=coordinate>\n"
                "[531, 582]\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )

    parser = ToolParser.get_tool_parser("qwen3_coder", _Tokenizer())

    content, tool_calls = await parser.extract_tool_calls([1, 2, 3], [_computer_use_tool_schema()])

    assert content == "Action:\n"
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "computer_use"
    assert json.loads(tool_calls[0].arguments) == {"action": "left_click", "coordinate": [531, 582]}
    assert parser.last_parse_error is None


@pytest.mark.asyncio
async def test_computer_use_tool_maps_benchmark_actions_to_native_web_osgym_payloads():
    tool = _computer_use_tool()

    cases = [
        ({"action": "mouse_move", "coordinate": [1, 2]}, [("MOVE_TO", {"x": 1, "y": 2})]),
        ({"action": "left_click", "coordinate": [3, 4]}, [("CLICK", {"x": 3, "y": 4, "button": "left"})]),
        ({"action": "right_click", "coordinate": [5, 6]}, [("RIGHT_CLICK", {"x": 5, "y": 6})]),
        ({"action": "middle_click", "coordinate": [7, 8]}, [("CLICK", {"x": 7, "y": 8, "button": "middle"})]),
        ({"action": "double_click", "coordinate": [9, 10]}, [("DOUBLE_CLICK", {"x": 9, "y": 10})]),
        ({"action": "triple_click", "coordinate": [11, 12]}, [("DOUBLE_CLICK", {"x": 11, "y": 12})]),
        ({"action": "left_click_drag", "coordinate": [13, 14]}, [("DRAG_TO", {"x": 13, "y": 14})]),
        ({"action": "type", "text": "abc"}, [("TYPING", {"text": "abc"})]),
        ({"action": "key", "keys": ["enter"]}, [("PRESS", {"key": "Enter"})]),
        ({"action": "key", "keys": ["ctrl", "c"]}, [("HOTKEY", {"keys": ["Control", "C"]})]),
        ({"action": "scroll", "pixels": 7}, [("SCROLL", {"dx": 0, "dy": -7})]),
        ({"action": "hscroll", "pixels": -3}, [("SCROLL", {"dx": 0, "dy": 3})]),
        ({"action": "wait", "time": 3}, [("WAIT", {})]),
        ({"action": "terminate", "status": "success"}, [("DONE", {})]),
        ({"action": "answer", "text": "done"}, [("DONE", {})]),
    ]

    for parameters, expected_actions in cases:
        tool.client.calls.clear()
        _, _, result = await tool.execute("instance-1", parameters)

        assert result["invalid_action"] is False, parameters
        sent_actions = tool.client.calls[-1]["actions"]
        assert [action.action_type for action in sent_actions] == [name for name, _ in expected_actions]
        for action, (_, expected_fields) in zip(sent_actions, expected_actions):
            for field, expected_value in expected_fields.items():
                assert getattr(action, field) == expected_value


@pytest.mark.asyncio
async def test_computer_use_click_modifier_wraps_exact_native_action():
    tool = _computer_use_tool()

    _, _, result = await tool.execute(
        "instance-1",
        {"action": "left_click", "coordinate": [531, 582], "text": "ctrl+shift"},
    )

    assert result["invalid_action"] is False
    sent_actions = tool.client.calls[-1]["actions"]
    assert [action.action_type for action in sent_actions] == [
        "KEY_DOWN",
        "KEY_DOWN",
        "CLICK",
        "KEY_UP",
        "KEY_UP",
    ]
    assert [sent_actions[0].key, sent_actions[1].key, sent_actions[3].key, sent_actions[4].key] == [
        "Control",
        "Shift",
        "Shift",
        "Control",
    ]
    assert sent_actions[2].x == 531
    assert sent_actions[2].y == 582
    assert sent_actions[2].button == "left"


@pytest.mark.asyncio
async def test_computer_use_click_can_reuse_cursor_from_previous_mouse_move():
    tool = _computer_use_tool()

    await tool.execute("instance-1", {"action": "mouse_move", "coordinate": [123, 456]})
    _, _, result = await tool.execute("instance-1", {"action": "left_click"})

    assert result["invalid_action"] is False
    sent_actions = tool.client.calls[-1]["actions"]
    assert [action.action_type for action in sent_actions] == ["CLICK"]
    assert sent_actions[0].x == 123
    assert sent_actions[0].y == 456


@pytest.mark.asyncio
async def test_computer_use_pointer_actions_fallback_to_origin_without_coordinate_or_cursor():
    cases = [
        ({"action": "left_click"}, ["CLICK"], {"x": 0, "y": 0, "button": "left"}),
        ({"action": "right_click"}, ["RIGHT_CLICK"], {"x": 0, "y": 0}),
        ({"action": "middle_click"}, ["CLICK"], {"x": 0, "y": 0, "button": "middle"}),
        ({"action": "double_click"}, ["DOUBLE_CLICK"], {"x": 0, "y": 0}),
        ({"action": "triple_click"}, ["DOUBLE_CLICK"], {"x": 0, "y": 0}),
        ({"action": "mouse_move"}, ["MOVE_TO"], {"x": 0, "y": 0}),
        ({"action": "left_click_drag"}, ["DRAG_TO"], {"x": 0, "y": 0}),
    ]

    for parameters, expected_action_types, expected_fields in cases:
        tool = _computer_use_tool()

        _, _, result = await tool.execute("instance-1", parameters)

        assert result["invalid_action"] is False, parameters
        sent_actions = tool.client.calls[-1]["actions"]
        assert [action.action_type for action in sent_actions] == expected_action_types
        for field, value in expected_fields.items():
            assert getattr(sent_actions[0], field) == value


def test_tool_parse_error_feedback_uses_computer_use_contract_when_active_tool_is_computer_use():
    loop = WebOsGymLoopMixin()

    feedback = loop._build_tool_parse_error_feedback(
        ToolParseError(kind="unknown_parse_error", message="the tool call could not be parsed."),
        active_tool_names=["computer_use"],
    )

    assert "Retry with exactly one corrected function call." in feedback
    assert "<function=computer_use>" in feedback
    assert "<parameter=action>" in feedback
    assert "left_click" in feedback
    assert "<function=CLICK>" not in feedback
    assert "The function name must be `computer`." not in feedback


@pytest.mark.asyncio
async def test_loop_executes_single_computer_use_tool_call_as_native_action_payload():
    tool = _computer_use_tool()
    loop = WebOsGymLoopMixin()
    agent_data = _agent_data(tool)
    agent_data.tool_calls = [
        FunctionCall(name="computer_use", arguments=json.dumps({"action": "left_click", "coordinate": [19, 974]})),
    ]

    tool_response, _, result = await loop._execute_web_osgym_tool_calls(agent_data)

    assert tool_response.text == "next"
    assert result["invalid_action"] is False
    sent_actions = tool.client.calls[-1]["actions"]
    assert [action.action_type for action in sent_actions] == ["CLICK"]
    assert sent_actions[0].x == 19
    assert sent_actions[0].y == 974


@pytest.mark.asyncio
async def test_loop_bundles_multiple_computer_use_tool_calls_as_native_action_payloads():
    tool = _computer_use_tool()
    loop = WebOsGymLoopMixin()
    loop.max_parallel_calls = 2
    agent_data = _agent_data(tool)
    agent_data.tool_calls = [
        FunctionCall(name="computer_use", arguments=json.dumps({"action": "left_click", "coordinate": [19, 974]})),
        FunctionCall(name="computer_use", arguments=json.dumps({"action": "type", "text": "hello"})),
    ]

    tool_response, _, result = await loop._execute_web_osgym_tool_calls(agent_data)

    assert tool_response.text == "next"
    assert result["invalid_action"] is False
    sent_actions = tool.client.calls[-1]["actions"]
    assert [action.action_type for action in sent_actions] == ["CLICK", "TYPING"]
    assert all(action.action_type != "computer_use" for action in sent_actions)


@pytest.mark.asyncio
async def test_loop_bundled_computer_use_click_reuses_prior_mouse_move_cursor():
    tool = _computer_use_tool()
    loop = WebOsGymLoopMixin()
    loop.max_parallel_calls = 2
    agent_data = _agent_data(tool)
    agent_data.tool_calls = [
        FunctionCall(name="computer_use", arguments=json.dumps({"action": "mouse_move", "coordinate": [321, 654]})),
        FunctionCall(name="computer_use", arguments=json.dumps({"action": "left_click"})),
    ]

    tool_response, _, result = await loop._execute_web_osgym_tool_calls(agent_data)

    assert tool_response.text == "next"
    assert result["invalid_action"] is False
    sent_actions = tool.client.calls[-1]["actions"]
    assert [action.action_type for action in sent_actions] == ["MOVE_TO", "CLICK"]
    assert sent_actions[0].x == 321
    assert sent_actions[0].y == 654
    assert sent_actions[1].x == 321
    assert sent_actions[1].y == 654


def test_active_tool_config_exposes_only_the_a100_style_computer_use_tool():
    data = yaml.safe_load(TOOL_CONFIG_PATH.read_text())

    tools = data["tools"]
    assert len(tools) == 1
    tool = tools[0]
    assert tool["class_name"] == "verl.tools.web_osgym_tool.WebOsGymTool"

    function = tool["tool_schema"]["function"]
    assert function["name"] == "computer_use"
    parameters = function["parameters"]
    assert parameters["required"] == ["action"]
    properties = parameters["properties"]
    assert set(properties["action"]["enum"]) == COMPUTER_USE_ACTIONS
    assert properties["coordinate"]["type"] == "array"
    assert properties["coordinate"]["minItems"] == 2
    assert properties["coordinate"]["maxItems"] == 2
    assert properties["status"]["enum"] == ["success", "failure"]
    assert "actions" not in properties
    assert function["name"] not in ACTION_NAMED_TOOLS


def test_active_prompt_uses_computer_use_and_not_action_named_tools():
    prompt = PROMPT_PATH.read_text()

    assert "computer_use" in prompt
    assert "<function=computer_use>" in prompt
    assert "left_click" in prompt
    assert "mouse_move" in prompt
    assert "terminate" in prompt
    for action_named_tool in ACTION_NAMED_TOOLS:
        assert action_named_tool not in prompt
