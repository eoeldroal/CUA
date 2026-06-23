from PIL import Image

from WebOSWorld.tau.runtime import (
    ObservationRecorder,
    append_assistant_to_api_history,
    append_observation_to_api_history,
    computer_use_tool_calls_to_server_actions,
    image_size,
    image_to_data_url,
)


def _image(color: str) -> Image.Image:
    return Image.new("RGB", (10, 12), color=color)


def test_observation_recorder_keeps_storage_ref_and_api_data_url_separate(tmp_path):
    recorder = ObservationRecorder(output_dir=tmp_path)

    image_ref, image_data_url = recorder.record(
        prompt_uid="prompt-1",
        turn_index=3,
        image=_image("white"),
        suffix="after_action",
    )

    assert image_ref == str(tmp_path / "prompt-1" / "turn_03_after_action.png")
    assert image_data_url.startswith("data:image/png;base64,")
    assert (tmp_path / "prompt-1" / "turn_03_after_action.png").exists()
    assert image_size(_image("blue")) == (10, 12)


def test_observation_recorder_without_output_dir_uses_data_url_for_both_refs():
    image_ref, image_data_url = ObservationRecorder(output_dir=None).record(
        prompt_uid="prompt-1",
        turn_index=0,
        image=_image("white"),
        suffix="initial",
    )

    assert image_ref == image_data_url
    assert image_ref.startswith("data:image/png;base64,")
    assert image_to_data_url(_image("white")).startswith("data:image/png;base64,")


def test_api_history_helpers_omit_reasoning_and_add_tool_result_then_observation():
    api_messages = []
    assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "This must stay out of API history.",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "computer_use",
                    "arguments": {"action": "left_click", "coordinate": [100, 200]},
                },
            }
        ],
    }

    tool_call_ids = append_assistant_to_api_history(api_messages, assistant, turn_index=2)
    append_observation_to_api_history(
        api_messages,
        tool_call_ids=tool_call_ids,
        observation_text="Updated.",
        image_data_url="data:image/png;base64,AAAA",
    )

    assert tool_call_ids == ["call_2_0"]
    assert "reasoning_content" not in api_messages[0]
    assert api_messages[0]["tool_calls"][0]["function"]["arguments"] == (
        '{"action": "left_click", "coordinate": [100, 200]}'
    )
    assert api_messages[1] == {
        "role": "tool",
        "tool_call_id": "call_2_0",
        "content": "Action executed. Inspect the updated observation in the next message.",
    }
    assert api_messages[2]["role"] == "user"
    assert api_messages[2]["content"][1]["type"] == "image_url"


def _computer_use_call(arguments):
    return {"type": "function", "function": {"name": "computer_use", "arguments": arguments}}


def test_computer_use_execution_helper_handles_modifiers_cursor_wait_and_scroll():
    server_actions, raw_payloads, cursor_x, cursor_y = computer_use_tool_calls_to_server_actions(
        [_computer_use_call({"action": "mouse_move", "coordinate": [500, 250]})],
        screen_width=100,
        screen_height=50,
    )

    assert raw_payloads == [{"action_type": "MOVE_TO", "coordinate": [500, 250]}]
    assert [action.model_dump(exclude_none=True) for action in server_actions] == [
        {"action_type": "MOVE_TO", "x": 50, "y": 12}
    ]
    assert (cursor_x, cursor_y) == (50, 12)

    server_actions, raw_payloads, cursor_x, cursor_y = computer_use_tool_calls_to_server_actions(
        [_computer_use_call({"action": "left_click", "text": "ctrl+shift"})],
        screen_width=100,
        screen_height=50,
        cursor_x=cursor_x,
        cursor_y=cursor_y,
    )

    assert raw_payloads == [
        {"action_type": "KEY_DOWN", "key": "Control"},
        {"action_type": "KEY_DOWN", "key": "Shift"},
        {"action_type": "CLICK", "button": "left"},
        {"action_type": "KEY_UP", "key": "Shift"},
        {"action_type": "KEY_UP", "key": "Control"},
    ]
    assert [action.model_dump(exclude_none=True) for action in server_actions] == [
        {"action_type": "KEY_DOWN", "key": "Control"},
        {"action_type": "KEY_DOWN", "key": "Shift"},
        {"action_type": "CLICK", "x": 50, "y": 12, "button": "left", "num_clicks": 1},
        {"action_type": "KEY_UP", "key": "Shift"},
        {"action_type": "KEY_UP", "key": "Control"},
    ]

    server_actions, raw_payloads, _, _ = computer_use_tool_calls_to_server_actions(
        [
            _computer_use_call({"action": "wait", "time": 1.5}),
            _computer_use_call({"action": "scroll", "pixels": 7}),
        ],
        screen_width=100,
        screen_height=50,
        cursor_x=cursor_x,
        cursor_y=cursor_y,
    )

    assert raw_payloads == [
        {"action_type": "WAIT", "duration": 1.5},
        {"action_type": "SCROLL", "dy": 7},
    ]
    assert [action.model_dump(exclude_none=True) for action in server_actions] == [
        {"action_type": "WAIT", "duration": 1.5},
        {"action_type": "SCROLL", "dx": 0, "dy": -7},
    ]
