import json
import unittest
from types import SimpleNamespace

from PIL import Image

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymRemoteError
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.tools.web_osgym_tool import WebOsGymTool


def _tool_schema(*, min_items: int | None = None, max_items: int | None = None) -> OpenAIFunctionToolSchema:
    actions_schema = {
        "type": "array",
        "description": "One or more Computer 13 actions.",
        "items": {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "description": "Computer 13 action type."},
                "x": {"type": "integer", "description": "Screen x coordinate."},
                "y": {"type": "integer", "description": "Screen y coordinate."},
                "text": {"type": "string", "description": "Typing payload."},
            },
            "required": ["action_type"],
        },
    }
    if min_items is not None:
        actions_schema["minItems"] = min_items
    if max_items is not None:
        actions_schema["maxItems"] = max_items

    return OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": "computer",
                "description": "Apply one or more low-level computer actions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "actions": actions_schema,
                    },
                    "required": ["actions"],
                },
            },
        }
    )


def _action_tool_schema(action_name: str, properties: dict | None = None, required: list[str] | None = None):
    return OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": action_name,
                "description": f"{action_name} action.",
                "parameters": {
                    "type": "object",
                    "properties": properties or {},
                    "required": required or [],
                },
            },
        }
    )


class TestWebOsGymTool(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _instance_state(**overrides):
        state = {
            "task_id": "12345",
            "request_id": 101,
            "include_a11y": False,
            "reward": None,
            "screen_width": 1000,
            "screen_height": 1000,
        }
        state.update(overrides)
        return state

    def test_tool_schema_preserves_nested_items(self):
        schema = _tool_schema().model_dump(exclude_unset=True, exclude_none=True)
        self.assertIn("items", schema["function"]["parameters"]["properties"]["actions"])

    def test_tool_rejects_timeout_below_minimum_safe_action_timeout(self):
        with self.assertRaises(ValueError) as exc:
            WebOsGymTool(
                config={
                    "base_url": "http://env",
                    "timeout": 30.0,
                    "minimum_safe_action_timeout": 45.0,
                },
                tool_schema=_tool_schema(),
            )

        self.assertIn("minimum_safe_action_timeout", str(exc.exception))

    async def test_tool_create_starts_session_and_stores_session_request_id(self):
        class _FakeClient:
            async def start(self, **kwargs):
                class _Response:
                    text = "A11Y_TREE:\nroot"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()

        instance_id, response = await tool.create(task_id="12345", request_id=101, include_a11y=True)

        self.assertEqual(response.text, "A11Y_TREE:\nroot")
        self.assertEqual(tool._instance_dict[instance_id]["request_id"], 101)
        self.assertEqual(tool._instance_dict[instance_id]["task_id"], "12345")

    async def test_tool_create_stores_screen_dimensions_from_initial_image(self):
        class _FakeClient:
            async def start(self, **kwargs):
                class _Response:
                    text = "A11Y_TREE:\nroot"
                    image = Image.new("RGB", (1920, 1080), "white")

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()

        instance_id, _ = await tool.create(task_id="12345", request_id=101, include_a11y=True)

        self.assertEqual(tool._instance_dict[instance_id]["screen_width"], 1920)
        self.assertEqual(tool._instance_dict[instance_id]["screen_height"], 1080)

    async def test_tool_create_emits_rollout_phase_trace_for_start_and_image_decode(self):
        class _FakeClient:
            async def start(self, **kwargs):
                del kwargs

                class _Response:
                    text = "A11Y_TREE:\nroot"
                    image_b64 = "initial-image-b64"
                    image = Image.new("RGB", (800, 600), "white")

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()

        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        stdout = StringIO()
        with patch.dict("os.environ", {"VERL_ROLLOUT_TRACE": "1"}, clear=False), redirect_stdout(stdout):
            await tool.create(task_id="12345", request_id=101, include_a11y=True)

        payloads = [
            json.loads(line.removeprefix("[ROLLOUT_TRACE] "))
            for line in stdout.getvalue().splitlines()
            if line.startswith("[ROLLOUT_TRACE] ")
        ]
        stages = {payload["stage"] for payload in payloads}
        self.assertIn("web_tool.start_http_begin", stages)
        self.assertIn("web_tool.start_http_done", stages)
        self.assertIn("web_tool.image_decode_done", stages)

        start_done = next(payload for payload in payloads if payload["stage"] == "web_tool.start_http_done")
        self.assertEqual(start_done["tool_request_id"], 101)
        self.assertEqual(start_done["task_id"], "12345")
        self.assertEqual(start_done["image_b64_len"], len("initial-image-b64"))

        image_done = next(
            payload
            for payload in payloads
            if payload["stage"] == "web_tool.image_decode_done" and payload.get("operation") == "start"
        )
        self.assertEqual(image_done["image_width"], 800)
        self.assertEqual(image_done["image_height"], 600)

    async def test_tool_create_does_not_restore_instance_when_start_fails(self):
        class _FakeClient:
            async def start(self, **kwargs):
                raise WebOsGymRemoteError(
                    op="start",
                    session_id=101,
                    task_id="12345",
                    error_type="gateway_busy",
                    message="Timed out waiting for gateway capacity.",
                )

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()

        with self.assertRaises(WebOsGymRemoteError):
            await tool.create(task_id="12345", request_id=101, include_a11y=True)

        self.assertEqual(tool._instance_dict, {})

    async def test_request_reward_detached_uses_copied_identifiers_after_local_release(self):
        class _FakeClient:
            def __init__(self):
                self.reward_calls = []

            async def reward(self, **kwargs):
                self.reward_calls.append(kwargs)
                return 0.0

        tool = WebOsGymTool(
            config={
                "base_url": "http://env",
                "timeout": 60.0,
                "minimum_safe_action_timeout": 45.0,
            },
            tool_schema=_tool_schema(),
        )
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.release("i1")
        reward_task = tool.request_reward_detached(request_id=101, task_id="12345")
        await reward_task

        self.assertEqual(tool._instance_dict, {})
        self.assertEqual(tool.client.reward_calls, [{"request_id": 101, "task_id": "12345"}])

    async def test_tool_execute_uses_same_session_request_id(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "A11Y_TREE:\nnext"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute(
            "i1",
            {"actions": [{"action_type": "CLICK", "x": 1, "y": 2}]},
        )

        self.assertEqual(response.text, "A11Y_TREE:\nnext")
        self.assertIsNone(reward)
        self.assertFalse(metrics["terminated"])
        self.assertEqual(metrics["action_count"], 1)
        self.assertEqual(seen["request_id"], 101)
        self.assertEqual(seen["task_id"], "12345")

    async def test_tool_execute_emits_rollout_phase_trace_for_http_and_image_decode(self):
        class _FakeClient:
            async def action(self, **kwargs):
                del kwargs

                class _Response:
                    text = "A11Y_TREE:\nnext"
                    image_b64 = "fake-image-b64"
                    image = Image.new("RGB", (640, 480), "white")

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        from io import StringIO
        from contextlib import redirect_stdout
        from unittest.mock import patch

        stdout = StringIO()
        with patch.dict("os.environ", {"VERL_ROLLOUT_TRACE": "1"}, clear=False), redirect_stdout(stdout):
            await tool.execute(
                "i1",
                {"actions": [{"action_type": "CLICK", "x": 1, "y": 2}]},
                agent_data=SimpleNamespace(request_id="agent-request-1", extra_fields={}),
            )

        payloads = [
            json.loads(line.removeprefix("[ROLLOUT_TRACE] "))
            for line in stdout.getvalue().splitlines()
            if line.startswith("[ROLLOUT_TRACE] ")
        ]
        stages = {payload["stage"] for payload in payloads}
        self.assertIn("web_tool.action_http_begin", stages)
        self.assertIn("web_tool.action_http_done", stages)
        self.assertIn("web_tool.image_decode_done", stages)
        self.assertIn("web_tool.action_complete", stages)

        action_done = next(payload for payload in payloads if payload["stage"] == "web_tool.action_http_done")
        self.assertEqual(action_done["agent_request_id"], "agent-request-1")
        self.assertEqual(action_done["tool_request_id"], 101)
        self.assertEqual(action_done["task_id"], "12345")
        self.assertEqual(action_done["image_b64_len"], len("fake-image-b64"))

        image_done = next(payload for payload in payloads if payload["stage"] == "web_tool.image_decode_done")
        self.assertEqual(image_done["image_width"], 640)
        self.assertEqual(image_done["image_height"], 480)

    async def test_tool_execute_logs_final_server_payload_before_action_request(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        with self.assertLogs("verl.tools.web_osgym_tool", level="INFO") as logs:
            await tool.execute("i1", {"actions": [{"action_type": "CLICK", "x": 1, "y": 2}]})

        log_text = "\n".join(logs.output)
        self.assertIn("[WebOsGymTool][ServerPayload]", log_text)
        self.assertIn("request_id=101", log_text)
        self.assertIn("task_id='12345'", log_text)
        self.assertIn("'action_type': 'CLICK'", log_text)
        self.assertEqual(seen["request_id"], 101)

    async def test_action_named_tool_execute_wraps_arguments_as_single_action(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(
            config={"base_url": "http://env"},
            tool_schema=_action_tool_schema(
                "CLICK",
                properties={
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "button": {"type": "string", "enum": ["left", "middle", "right"]},
                    "num_clicks": {"type": "integer"},
                },
            ),
        )
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute("i1", {"x": 1, "y": 2})

        self.assertEqual(response.text, "next")
        self.assertIsNone(reward)
        self.assertEqual(metrics["action_count"], 1)
        action = seen["actions"][0]
        self.assertEqual(action.action_type, "CLICK")
        self.assertEqual(action.x, 1)
        self.assertEqual(action.y, 2)
        self.assertEqual(action.button, "left")
        self.assertEqual(action.num_clicks, 1)

    async def test_action_named_scroll_defaults_missing_dx_to_zero(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(
            config={"base_url": "http://env"},
            tool_schema=_action_tool_schema(
                "SCROLL",
                properties={
                    "dx": {"type": "integer"},
                    "dy": {"type": "integer"},
                },
                required=["dy"],
            ),
        )
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute("i1", {"dy": -500})

        self.assertEqual(response.text, "next")
        self.assertIsNone(reward)
        self.assertFalse(metrics["invalid_action"])
        action = seen["actions"][0]
        self.assertEqual(action.action_type, "SCROLL")
        self.assertEqual(action.dx, 0)
        self.assertEqual(action.dy, 500)

    async def test_action_named_wait_duration_expands_to_multiple_wait_steps(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(
            config={"base_url": "http://env"},
            tool_schema=_action_tool_schema(
                "WAIT",
                properties={
                    "duration": {"type": "number"},
                },
            ),
        )
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute("i1", {"duration": 2.0})

        self.assertEqual(response.text, "next")
        self.assertIsNone(reward)
        self.assertFalse(metrics["invalid_action"])
        self.assertEqual(metrics["action_count"], 2)
        self.assertEqual([action.action_type for action in seen["actions"]], ["WAIT", "WAIT"])

    async def test_bundled_wait_timeout_alias_expands_to_multiple_wait_steps(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute(
            "i1",
            {"actions": [{"action_type": "WAIT", "timeout": "2"}]},
        )

        self.assertEqual(response.text, "next")
        self.assertIsNone(reward)
        self.assertFalse(metrics["invalid_action"])
        self.assertEqual(metrics["action_count"], 2)
        self.assertEqual([action.action_type for action in seen["actions"]], ["WAIT", "WAIT"])

    async def test_action_named_tool_rejects_backend_actions_argument(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(
            config={"base_url": "http://env"},
            tool_schema=_action_tool_schema("DONE"),
        )
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute("i1", {"actions": [{"action_type": "DONE"}]})

        self.assertIn("DONE does not accept parameter(s): actions", response.text)
        self.assertIsNone(reward)
        self.assertTrue(metrics["invalid_action"])
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_marks_done_fail_as_terminal_without_fetching_reward(self):
        class _FakeClient:
            async def action(self, **kwargs):
                class _Response:
                    text = "done"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        _, _, metrics = await tool.execute("i1", {"actions": [{"action_type": "DONE"}]})
        self.assertTrue(metrics["terminated"])
        self.assertEqual(metrics["termination_reason"], "model_done")

    async def test_tool_execute_preserves_multi_action_payload(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute(
            "i1",
            {
                "actions": [
                    {"action_type": "MOVE_TO", "x": 1, "y": 2},
                    {"action_type": "CLICK", "x": 1, "y": 2},
                ]
            },
        )

        self.assertEqual(len(seen["actions"]), 2)
        self.assertEqual(seen["actions"][0].action_type, "MOVE_TO")
        self.assertEqual(seen["actions"][1].action_type, "CLICK")

    async def test_tool_execute_defaults_click_button_and_num_clicks(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "CLICK", "x": 10, "y": 20}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "CLICK")
        self.assertEqual(action.button, "left")
        self.assertEqual(action.num_clicks, 1)
        self.assertEqual(action.x, 10)
        self.assertEqual(action.y, 20)

    async def test_tool_execute_allows_right_click_button_in_click_action(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "CLICK", "x": 10, "y": 20, "button": "right"}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "CLICK")
        self.assertEqual(action.button, "right")
        self.assertEqual(action.num_clicks, 1)

    async def test_tool_execute_allows_middle_click_button_in_click_action(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "CLICK", "x": 10, "y": 20, "button": "middle"}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "CLICK")
        self.assertEqual(action.button, "middle")
        self.assertEqual(action.num_clicks, 1)

    async def test_tool_execute_normalizes_press_key_alias(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "PRESS", "key": "enter"}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "PRESS")
        self.assertEqual(action.key, "Enter")

    async def test_tool_execute_normalizes_press_function_key_and_delete_aliases(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "PRESS", "key": "f3"}]})
        action = seen["actions"][0]
        self.assertEqual(action.key, "F3")

        await tool.execute("i1", {"actions": [{"action_type": "PRESS", "key": "suppr"}]})
        action = seen["actions"][0]
        self.assertEqual(action.key, "Delete")

    async def test_tool_execute_normalizes_hotkey_key_aliases(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["ctrl", "right"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Control", "ArrowRight"])

    async def test_tool_execute_normalizes_hotkey_command_alias_to_control(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["cmd", "a"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Control", "A"])

    async def test_tool_execute_normalizes_hotkey_controlormeta_alias_to_control(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["ControlOrMeta", "a"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Control", "A"])

    async def test_tool_execute_splits_hotkey_combo_string(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["ctrl+a"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Control", "A"])

    async def test_tool_execute_splits_hotkey_combo_string_with_spaces(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["cmd + shift + t"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Control", "Shift", "T"])

    async def test_tool_execute_normalizes_hotkey_function_key_and_win_aliases(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["win", "f2"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Meta", "F2"])

    async def test_action_named_tool_execute_normalizes_press_key_alias(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(
            config={"base_url": "http://env"},
            tool_schema=_action_tool_schema(
                "PRESS",
                properties={
                    "key": {"type": "string"},
                },
                required=["key"],
            ),
        )
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"key": "esc"})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "PRESS")
        self.assertEqual(action.key, "Escape")

    async def test_action_named_tool_execute_normalizes_meta_alias_to_meta(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(
            config={"base_url": "http://env"},
            tool_schema=_action_tool_schema(
                "PRESS",
                properties={
                    "key": {"type": "string"},
                },
                required=["key"],
            ),
        )
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"key": "meta"})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "PRESS")
        self.assertEqual(action.key, "Meta")

    async def test_tool_execute_normalizes_hotkey_super_alias_to_meta(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["super+e"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Meta", "E"])

    async def test_tool_execute_normalizes_hotkey_windows_alias_to_meta(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "HOTKEY", "keys": ["windows", "left"]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "HOTKEY")
        self.assertEqual(action.keys, ["Meta", "ArrowLeft"])

    async def test_tool_execute_rejects_press_combo_string(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, _, metrics = await tool.execute("i1", {"actions": [{"action_type": "PRESS", "key": "ctrl+a"}]})

        self.assertIn("PRESS expects a single key name", response.text)
        self.assertTrue(metrics["invalid_action"])
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_rejects_key_down_combo_string(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, _, metrics = await tool.execute("i1", {"actions": [{"action_type": "KEY_DOWN", "key": "ctrl+a"}]})

        self.assertIn("KEY_DOWN expects a single key name", response.text)
        self.assertTrue(metrics["invalid_action"])
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_uses_current_cursor_for_click_without_coordinates(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute(
            "i1",
            {"actions": [{"action_type": "MOVE_TO", "x": 10, "y": 20}, {"action_type": "CLICK"}]},
        )

        action = seen["actions"][1]
        self.assertEqual(action.action_type, "CLICK")
        self.assertEqual(action.x, 10)
        self.assertEqual(action.y, 20)
        self.assertEqual(action.button, "left")
        self.assertEqual(action.num_clicks, 1)

    async def test_tool_execute_normalizes_left_click_alias_to_click(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state(screen_width=1920, screen_height=1080)

        await tool.execute("i1", {"actions": [{"action_type": "LEFT_CLICK", "coordinate": [528, 582]}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "CLICK")
        self.assertEqual((action.x, action.y), (1014, 629))
        self.assertEqual(action.button, "left")
        self.assertEqual(action.num_clicks, 1)

    async def test_tool_execute_expands_typing_enter_flag_to_press_enter(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute(
            "i1",
            {"actions": [{"action_type": "TYPING", "text": "mkdir -p clean039", "clear": True, "enter": True}]},
        )

        self.assertEqual(len(seen["actions"]), 2)
        typing_action = seen["actions"][0]
        enter_action = seen["actions"][1]
        self.assertEqual(typing_action.action_type, "TYPING")
        self.assertEqual(typing_action.text, "mkdir -p clean039")
        self.assertEqual(enter_action.action_type, "PRESS")
        self.assertEqual(enter_action.key, "Enter")

    async def test_tool_execute_defaults_mouse_down_button_to_left(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "MOUSE_DOWN"}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "MOUSE_DOWN")
        self.assertEqual(action.button, "left")

    async def test_tool_execute_allows_explicit_mouse_up_button(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "MOUSE_UP", "button": "middle"}]})

        action = seen["actions"][0]
        self.assertEqual(action.action_type, "MOUSE_UP")
        self.assertEqual(action.button, "middle")

    async def test_tool_execute_uses_current_cursor_for_right_click_without_coordinates(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute(
            "i1",
            {"actions": [{"action_type": "MOVE_TO", "x": 10, "y": 20}, {"action_type": "RIGHT_CLICK"}]},
        )

        action = seen["actions"][1]
        self.assertEqual(action.action_type, "RIGHT_CLICK")
        self.assertEqual(action.x, 10)
        self.assertEqual(action.y, 20)

    async def test_tool_execute_rejects_coordinate_free_click_before_cursor_is_known(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, _, metrics = await tool.execute("i1", {"actions": [{"action_type": "CLICK"}]})

        self.assertIn("CLICK omitted coordinate", response.text)
        self.assertTrue(metrics["invalid_action"])
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_rejects_coordinate_free_right_click_before_cursor_is_known(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, _, metrics = await tool.execute("i1", {"actions": [{"action_type": "RIGHT_CLICK"}]})

        self.assertIn("RIGHT_CLICK omitted coordinate", response.text)
        self.assertTrue(metrics["invalid_action"])
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_rejects_action_bundles_above_schema_max_items(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema(min_items=1, max_items=2))
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, _, metrics = await tool.execute(
            "i1",
            {
                "actions": [
                    {"action_type": "WAIT"},
                    {"action_type": "WAIT"},
                    {"action_type": "WAIT"},
                ]
            },
        )

        self.assertIn("between 1 and 2 actions", response.text)
        self.assertIn("got 3", response.text)
        self.assertIn("No actions were executed", response.text)
        self.assertTrue(metrics["invalid_action"])
        self.assertEqual(metrics["action_count"], 0)
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_uses_current_cursor_for_double_click_without_coordinates(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute(
            "i1",
            {"actions": [{"action_type": "MOVE_TO", "x": 5, "y": 6}, {"action_type": "DOUBLE_CLICK"}]},
        )

        action = seen["actions"][1]
        self.assertEqual(action.action_type, "DOUBLE_CLICK")
        self.assertEqual(action.x, 5)
        self.assertEqual(action.y, 6)

    async def test_tool_execute_scales_drag_to_coordinates_and_updates_cursor(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state(screen_width=1920, screen_height=1080)

        await tool.execute(
            "i1",
            {"actions": [{"action_type": "DRAG_TO", "x": 528, "y": 582}, {"action_type": "CLICK"}]},
        )

        drag_action = seen["actions"][0]
        click_action = seen["actions"][1]
        self.assertEqual(drag_action.action_type, "DRAG_TO")
        self.assertEqual((drag_action.x, drag_action.y), (1014, 629))
        self.assertEqual(click_action.action_type, "CLICK")
        self.assertEqual((click_action.x, click_action.y), (1014, 629))

    async def test_tool_execute_restores_cursor_from_agent_extra_fields(self):
        seen = {}

        class _AgentData:
            extra_fields = {"web_osgym_cursor_x": 7, "web_osgym_cursor_y": 8}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        await tool.execute("i1", {"actions": [{"action_type": "CLICK"}]}, agent_data=_AgentData())

        action = seen["actions"][0]
        self.assertEqual(action.x, 7)
        self.assertEqual(action.y, 8)

    async def test_tool_execute_restores_screen_dimensions_from_agent_extra_fields(self):
        seen = {}

        class _AgentData:
            extra_fields = {
                "web_osgym_screen_width": 1920,
                "web_osgym_screen_height": 1080,
            }

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state(screen_width=None, screen_height=None)

        await tool.execute("i1", {"actions": [{"action_type": "CLICK", "x": 528, "y": 582}]}, agent_data=_AgentData())

        action = seen["actions"][0]
        self.assertEqual(action.x, 1014)
        self.assertEqual(action.y, 629)

    async def test_tool_execute_rejects_coordinate_free_double_click_before_cursor_is_known(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, _, metrics = await tool.execute("i1", {"actions": [{"action_type": "DOUBLE_CLICK"}]})

        self.assertIn("DOUBLE_CLICK omitted coordinate", response.text)
        self.assertTrue(metrics["invalid_action"])
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_returns_observation_for_gateway_error_response(self):
        class _FakeClient:
            async def action(self, **kwargs):
                class _Response:
                    status = "error"
                    error_type = "fail_request_handle"
                    message = "WEBGYM-RL failed to handle request."
                    text = None
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute(
            "i1", {"actions": [{"action_type": "SCROLL", "dx": 0, "dy": -10}]}
        )

        self.assertIn("Web/OSGym environment error", response.text)
        self.assertIn("WEBGYM-RL failed to handle request.", response.text)
        self.assertIsNone(reward)
        self.assertFalse(metrics["terminated"])
        self.assertTrue(metrics["invalid_action"])
        self.assertEqual(metrics["action_count"], 1)

    async def test_tool_execute_returns_observation_for_invalid_action_item(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute("i1", {"actions": ["DONE"]})

        self.assertIn("Invalid Web/OSGym action payload", response.text)
        self.assertIsNone(reward)
        self.assertFalse(metrics["terminated"])
        self.assertTrue(metrics["invalid_action"])
        self.assertEqual(metrics["action_count"], 0)
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_returns_observation_for_non_object_arguments(self):
        class _FakeClient:
            def __init__(self):
                self.action_called = False

            async def action(self, **kwargs):
                self.action_called = True

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        response, reward, metrics = await tool.execute("i1", ["DONE"])

        self.assertIn("Web/OSGym tool arguments must be an object", response.text)
        self.assertIsNone(reward)
        self.assertFalse(metrics["terminated"])
        self.assertTrue(metrics["invalid_action"])
        self.assertEqual(metrics["action_count"], 0)
        self.assertFalse(tool.client.action_called)

    async def test_tool_execute_scales_1000_grid_coordinates_to_screen_pixels(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state(screen_width=1920, screen_height=1080)

        await tool.execute("i1", {"actions": [{"action_type": "CLICK", "x": 528, "y": 582}]})

        action = seen["actions"][0]
        self.assertEqual(action.x, 1014)
        self.assertEqual(action.y, 629)

    async def test_tool_execute_uses_top_left_origin_for_1000_grid(self):
        seen = {}

        class _FakeClient:
            async def action(self, **kwargs):
                seen.update(kwargs)

                class _Response:
                    text = "next"
                    image = None

                return _Response()

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state(screen_width=1920, screen_height=1080)

        await tool.execute("i1", {"actions": [{"action_type": "MOVE_TO", "x": 0, "y": 0}, {"action_type": "CLICK"}]})

        move_action = seen["actions"][0]
        click_action = seen["actions"][1]
        self.assertEqual((move_action.x, move_action.y), (0, 0))
        self.assertEqual((click_action.x, click_action.y), (0, 0))

    async def test_tool_calc_reward_uses_existing_session_request_id(self):
        class _FakeClient:
            async def reward(self, **kwargs):
                assert kwargs["request_id"] == 101
                assert kwargs["task_id"] == "12345"
                return 1.0

        tool = WebOsGymTool(config={"base_url": "http://env"}, tool_schema=_tool_schema())
        tool.client = _FakeClient()
        tool._instance_dict["i1"] = self._instance_state()

        reward = await tool.calc_reward("i1")
        self.assertEqual(reward, 1.0)
