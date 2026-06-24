"""Shared WebOSGym tau* collection runtime helpers."""

from __future__ import annotations

import base64
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymAction


def append_teacher_guidance_to_system_prompt(system_prompt: str, teacher_guidance: str | None) -> str:
    guidance = (teacher_guidance or "").strip()
    if not guidance:
        return system_prompt
    return f"{system_prompt.rstrip()}\n\n{guidance}"


def image_to_data_url(image: Image.Image, *, image_format: str = "PNG") -> str:
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/png" if image_format.upper() == "PNG" else f"image/{image_format.lower()}"
    return f"data:{mime};base64,{encoded}"


def image_size(image: Image.Image | None) -> tuple[int, int]:
    size = getattr(image, "size", None)
    if not size or len(size) != 2:
        return 1000, 1000
    return int(size[0]), int(size[1])


class ObservationRecorder:
    """Persist observation images when requested and always return an API data URL."""

    def __init__(self, output_dir: str | Path | None):
        self.output_dir = Path(output_dir) if output_dir is not None else None

    def record(
        self,
        *,
        prompt_uid: str,
        turn_index: int,
        image: Image.Image | None,
        suffix: str,
    ) -> tuple[str | None, str | None]:
        if image is None:
            return None, None
        data_url = image_to_data_url(image)
        if self.output_dir is None:
            return data_url, data_url
        task_dir = self.output_dir / prompt_uid
        task_dir.mkdir(parents=True, exist_ok=True)
        image_path = task_dir / f"turn_{turn_index:02d}_{suffix}.png"
        image.save(image_path)
        return str(image_path), data_url


def tau_tool_observation_message(observation_text: str | None, image_ref: str | None) -> dict[str, Any]:
    if image_ref:
        content: list[dict[str, Any]] = [{"type": "image", "image": image_ref}]
        if observation_text:
            content.append({"type": "text", "text": observation_text})
        return {"role": "tool", "content": content}
    return {"role": "tool", "content": observation_text or ""}


def api_observation_content(
    *,
    instruction: str | None,
    observation_text: str | None,
    image_data_url: str | None,
    turn_label: str,
) -> list[dict[str, Any]]:
    text_parts = []
    if instruction:
        text_parts.append(f"Task: {instruction}")
    text_parts.append(f"{turn_label}: {observation_text or 'Use the screenshot to decide the next action.'}")
    text_parts.append(
        "Call exactly one computer_use tool. Use action=terminate with status=success only when the task is complete."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(text_parts)}]
    if image_data_url:
        content.append({"type": "image_url", "image_url": {"url": image_data_url}})
    return content


def _scale_relative_coordinate(value: int, screen_extent: int, axis_name: str) -> int:
    if not 0 <= value <= 999:
        raise ValueError(f"{axis_name} must be within the 1000x1000 coordinate grid, got {value}")
    if screen_extent <= 0:
        raise ValueError(f"screen {axis_name} extent must be positive, got {screen_extent}")
    return round(value * (screen_extent - 1) / 999)


_PLAYWRIGHT_KEY_ALIASES = {
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "Space",
    "spacebar": "Space",
    "backspace": "Backspace",
    "delete": "Delete",
    "del": "Delete",
    "ctrl": "Control",
    "control": "Control",
    "alt": "Alt",
    "shift": "Shift",
    "cmd": "Control",
    "command": "Control",
    "meta": "Meta",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
}


COMPUTER_USE_TOOL_NAME = "computer_use"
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
COMPUTER_USE_MODIFIED_ACTIONS = {
    "left_click",
    "left_click_drag",
    "right_click",
    "middle_click",
    "double_click",
    "triple_click",
    "scroll",
    "hscroll",
}


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def computer_use_tool_call_to_pr451_xml(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise ValueError("tool_call.function must be a dict")
    name = function.get("name")
    if name != COMPUTER_USE_TOOL_NAME:
        raise ValueError(f"Tau* trainable target only accepts computer_use tool calls, got {name!r}")
    arguments = function.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise ValueError("computer_use arguments must be a dict")

    parameter_names = ["action", "keys", "text", "coordinate", "pixels", "time", "status"]
    parameter_names.extend(sorted(key for key in arguments if key not in parameter_names))
    lines = ["<tool_call>", f"<function={COMPUTER_USE_TOOL_NAME}>"]
    for parameter_name in parameter_names:
        if parameter_name not in arguments:
            continue
        value = arguments[parameter_name]
        if isinstance(value, str):
            rendered_value = value
        else:
            rendered_value = json.dumps(value, ensure_ascii=False)
        lines.extend(
            [
                f"<parameter={parameter_name}>",
                rendered_value,
                "</parameter>",
            ]
        )
    lines.extend([f"</function>", "</tool_call>"])
    return "\n".join(lines)


def _strip_tool_call_blocks(text: str | None) -> str:
    if not text:
        return ""
    return _TOOL_CALL_BLOCK_RE.sub("", text).strip()


def canonicalize_assistant_for_pr451_sft(assistant: dict[str, Any]) -> dict[str, Any]:
    """Convert a provider assistant response into the PR #451 trainable target form.

    Collection still uses the raw structured tool_calls for execution. This
    canonical view is only for tau_messages/SFT so the executable action is in
    assistant.content, the field consumed by the PR #451 qwen35vl benchmark.
    """

    if assistant.get("role", "assistant") != "assistant":
        raise ValueError(f"Expected assistant message, got role={assistant.get('role')!r}")

    raw_content = assistant.get("content") or ""
    if not isinstance(raw_content, str):
        raw_content = str(raw_content)
    raw_reasoning = assistant.get("reasoning_content") or ""
    if not isinstance(raw_reasoning, str):
        raw_reasoning = str(raw_reasoning)

    tool_calls = assistant.get("tool_calls") or []
    if tool_calls:
        content = "\n".join(computer_use_tool_call_to_pr451_xml(tool_call) for tool_call in tool_calls)
        extra_reasoning = _strip_tool_call_blocks(raw_content)
    else:
        content_blocks = _TOOL_CALL_BLOCK_RE.findall(raw_content)
        content = "\n".join(block.strip() for block in content_blocks) if content_blocks else raw_content.strip()
        extra_reasoning = _strip_tool_call_blocks(raw_content) if content_blocks else ""

    reasoning_parts = []
    stripped_reasoning = _strip_tool_call_blocks(raw_reasoning)
    if stripped_reasoning:
        reasoning_parts.append(stripped_reasoning)
    if extra_reasoning:
        reasoning_parts.append(extra_reasoning)

    canonical = {
        "role": "assistant",
        "content": content,
    }
    if reasoning_parts:
        canonical["reasoning_content"] = "\n".join(reasoning_parts)
    return canonical


def _normalize_key(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return value
    normalized = _PLAYWRIGHT_KEY_ALIASES.get(stripped.lower(), stripped)
    if isinstance(normalized, str) and len(normalized) == 1 and normalized.isalpha():
        return normalized.upper()
    return normalized


def _is_combo_key_string(value: Any) -> bool:
    return isinstance(value, str) and "+" in value


def _extract_coordinate_pair(value: Any) -> list[int] | None:
    if not isinstance(value, list | tuple) or len(value) < 2:
        return None
    try:
        x = int(value[0])
        y = int(value[1])
    except (TypeError, ValueError):
        return None
    return [x, y]


def _coordinate(
    arguments: dict[str, Any],
    action_name: str,
    *,
    required: bool = True,
    default_origin: bool = False,
) -> list[int] | None:
    pair = _extract_coordinate_pair(arguments.get("coordinate"))
    if pair is None:
        if default_origin:
            return [0, 0]
        if not required:
            return None
        raise ValueError(f"computer_use action {action_name!r} requires coordinate as [x, y]")
    return pair


def _numeric_pixels(arguments: dict[str, Any], action_name: str) -> int:
    pixels = arguments.get("pixels")
    if pixels is None or isinstance(pixels, bool):
        raise ValueError(f"computer_use action {action_name!r} requires numeric pixels")
    try:
        return int(pixels)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"computer_use action {action_name!r} requires numeric pixels") from exc


def _positive_duration(arguments: dict[str, Any]) -> float | None:
    value = arguments.get("time")
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("computer_use action 'wait' requires numeric time")
    try:
        duration = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("computer_use action 'wait' requires numeric time") from exc
    if duration <= 0:
        raise ValueError("computer_use action 'wait' requires positive time")
    return duration


def _keys(arguments: dict[str, Any]) -> list[Any]:
    keys = arguments.get("keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError("computer_use action 'key' requires a non-empty keys array")
    return keys


def _modifier_keys(text: Any) -> list[Any]:
    if not isinstance(text, str) or not text.strip():
        return []
    keys = []
    for part in text.split("+"):
        key = part.strip()
        if key:
            keys.append(_normalize_key(key))
    return keys


def _wrap_modifiers(raw_actions: list[dict[str, Any]], arguments: dict[str, Any]) -> list[dict[str, Any]]:
    action_name = arguments.get("action")
    if action_name not in COMPUTER_USE_MODIFIED_ACTIONS:
        return raw_actions
    modifier_keys = _modifier_keys(arguments.get("text"))
    if not modifier_keys:
        return raw_actions
    key_downs = [{"action_type": "KEY_DOWN", "key": key} for key in modifier_keys]
    key_ups = [{"action_type": "KEY_UP", "key": key} for key in reversed(modifier_keys)]
    return key_downs + raw_actions + key_ups


def computer_use_arguments_to_raw_actions(
    arguments: dict[str, Any],
    *,
    has_known_cursor: bool = False,
) -> list[WebOsGymAction]:
    action_name = arguments.get("action")
    if not isinstance(action_name, str) or not action_name.strip():
        raise ValueError("computer_use requires parameter: action")
    action_name = action_name.strip()
    if action_name not in COMPUTER_USE_ACTIONS:
        raise ValueError(f"computer_use.action must be one of {sorted(COMPUTER_USE_ACTIONS)}, got {action_name!r}")

    if action_name == "mouse_move":
        raw_actions = [{"action_type": "MOVE_TO", "coordinate": _coordinate(arguments, action_name, default_origin=True)}]
    elif action_name == "left_click":
        raw_action = {"action_type": "CLICK", "button": "left"}
        coordinate = _coordinate(arguments, action_name, required=False)
        if coordinate is not None:
            raw_action["coordinate"] = coordinate
        elif not has_known_cursor:
            raw_action["coordinate"] = [0, 0]
        raw_actions = [raw_action]
    elif action_name == "right_click":
        raw_action = {"action_type": "RIGHT_CLICK"}
        coordinate = _coordinate(arguments, action_name, required=False)
        if coordinate is not None:
            raw_action["coordinate"] = coordinate
        elif not has_known_cursor:
            raw_action["coordinate"] = [0, 0]
        raw_actions = [raw_action]
    elif action_name == "middle_click":
        raw_action = {"action_type": "CLICK", "button": "middle"}
        coordinate = _coordinate(arguments, action_name, required=False)
        if coordinate is not None:
            raw_action["coordinate"] = coordinate
        elif not has_known_cursor:
            raw_action["coordinate"] = [0, 0]
        raw_actions = [raw_action]
    elif action_name in {"double_click", "triple_click"}:
        raw_action = {"action_type": "DOUBLE_CLICK"}
        coordinate = _coordinate(arguments, action_name, required=False)
        if coordinate is not None:
            raw_action["coordinate"] = coordinate
        elif not has_known_cursor:
            raw_action["coordinate"] = [0, 0]
        raw_actions = [raw_action]
    elif action_name == "left_click_drag":
        raw_actions = [{"action_type": "DRAG_TO", "coordinate": _coordinate(arguments, action_name, default_origin=True)}]
    elif action_name == "type":
        text = arguments.get("text")
        if not isinstance(text, str):
            raise ValueError("computer_use action 'type' requires text")
        raw_actions = [{"action_type": "TYPING", "text": text}]
    elif action_name == "key":
        keys = _keys(arguments)
        if len(keys) == 1 and not _is_combo_key_string(keys[0]):
            raw_actions = [{"action_type": "PRESS", "key": keys[0]}]
        else:
            raw_actions = [{"action_type": "HOTKEY", "keys": keys}]
    elif action_name in {"scroll", "hscroll"}:
        raw_actions = [{"action_type": "SCROLL", "dy": _numeric_pixels(arguments, action_name)}]
    elif action_name == "wait":
        raw_action = {"action_type": "WAIT"}
        duration = _positive_duration(arguments)
        if duration is not None:
            raw_action["duration"] = duration
        raw_actions = [raw_action]
    elif action_name in {"terminate", "answer"}:
        raw_actions = [{"action_type": "DONE"}]
    else:
        raise ValueError(f"Unsupported computer_use action: {action_name}")

    return [WebOsGymAction(**payload) for payload in _wrap_modifiers(raw_actions, arguments)]


def _scale_actions_to_screen(
    actions: list[WebOsGymAction],
    *,
    screen_width: int,
    screen_height: int,
    cursor_x: int | None = None,
    cursor_y: int | None = None,
) -> tuple[list[WebOsGymAction], int | None, int | None]:
    scaled: list[WebOsGymAction] = []
    for action in actions:
        action_type = action.action_type
        payload = action.model_dump(exclude_none=True)
        if action_type in {"CLICK", "RIGHT_CLICK", "DOUBLE_CLICK", "MOVE_TO", "DRAG_TO"}:
            if action.coordinate is not None:
                x, y = int(action.coordinate[0]), int(action.coordinate[1])
                pixel_x = _scale_relative_coordinate(x, screen_width, "x")
                pixel_y = _scale_relative_coordinate(y, screen_height, "y")
            elif action.x is not None and action.y is not None:
                pixel_x = _scale_relative_coordinate(int(action.x), screen_width, "x")
                pixel_y = _scale_relative_coordinate(int(action.y), screen_height, "y")
            elif cursor_x is not None and cursor_y is not None:
                pixel_x, pixel_y = cursor_x, cursor_y
            else:
                raise ValueError(f"{action_type} requires coordinate or known cursor position")

            payload.pop("coordinate", None)
            payload["x"] = pixel_x
            payload["y"] = pixel_y
            cursor_x, cursor_y = pixel_x, pixel_y
            if action_type == "CLICK":
                payload["button"] = action.button or "left"
                payload["num_clicks"] = 1 if action.num_clicks is None else int(action.num_clicks)
        elif action_type in {"PRESS", "KEY_DOWN", "KEY_UP"} and action.key is not None:
            payload["key"] = _normalize_key(action.key)
        elif action_type == "HOTKEY" and action.keys is not None:
            payload["keys"] = [_normalize_key(key) for key in action.keys]
        elif action_type == "SCROLL":
            dx = 0 if action.dx is None else int(action.dx)
            dy = 0 if action.dy is None else int(action.dy)
            payload["dx"] = -dx
            payload["dy"] = -dy
        scaled.append(WebOsGymAction(**payload))
    return scaled, cursor_x, cursor_y


def computer_use_tool_calls_to_server_actions(
    tool_calls: list[dict[str, Any]],
    *,
    screen_width: int,
    screen_height: int,
    cursor_x: int | None = None,
    cursor_y: int | None = None,
) -> tuple[list[WebOsGymAction], list[dict[str, Any]], int | None, int | None]:
    raw_actions: list[WebOsGymAction] = []
    server_actions: list[WebOsGymAction] = []
    for tool_call in tool_calls:
        function = tool_call.get("function")
        if not isinstance(function, dict):
            raise ValueError("tool_call.function must be a dict")
        name = function.get("name")
        if name != COMPUTER_USE_TOOL_NAME:
            raise ValueError(f"Tau* collection only accepts computer_use tool calls, got {name!r}")
        arguments = function.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise ValueError("computer_use arguments must be a dict")
        has_known_cursor = cursor_x is not None and cursor_y is not None
        call_raw_actions = computer_use_arguments_to_raw_actions(arguments, has_known_cursor=has_known_cursor)
        call_server_actions, cursor_x, cursor_y = _scale_actions_to_screen(
            call_raw_actions,
            screen_width=screen_width,
            screen_height=screen_height,
            cursor_x=cursor_x,
            cursor_y=cursor_y,
        )
        raw_actions.extend(call_raw_actions)
        server_actions.extend(call_server_actions)

    terminal_actions = [action for action in raw_actions if action.action_type in {"DONE", "FAIL"}]
    if terminal_actions and len(raw_actions) != 1:
        raise ValueError("terminate/answer must be sent as a standalone computer_use call")

    action_payloads = [action.model_dump(exclude_none=True) for action in raw_actions]
    return server_actions, action_payloads, cursor_x, cursor_y


def append_assistant_to_api_history(
    api_messages: list[dict[str, Any]],
    assistant: dict[str, Any],
    turn_index: int,
) -> list[str]:
    api_tool_calls = []
    tool_call_ids = []
    for call_index, tool_call in enumerate(assistant.get("tool_calls") or []):
        function = tool_call["function"]
        tool_call_id = f"call_{turn_index}_{call_index}"
        tool_call_ids.append(tool_call_id)
        api_tool_calls.append(
            {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": function["name"],
                    "arguments": json.dumps(function.get("arguments") or {}, ensure_ascii=False),
                },
            }
        )
    api_messages.append(
        {
            "role": "assistant",
            "content": assistant.get("content") or "",
            "tool_calls": api_tool_calls,
        }
    )
    return tool_call_ids


def append_observation_to_api_history(
    api_messages: list[dict[str, Any]],
    *,
    tool_call_ids: list[str],
    observation_text: str | None,
    image_data_url: str | None,
) -> None:
    for tool_call_id in tool_call_ids:
        api_messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": "Action executed. Inspect the updated observation in the next message.",
            }
        )
    api_messages.append(
        {
            "role": "user",
            "content": api_observation_content(
                instruction=None,
                observation_text=observation_text,
                image_data_url=image_data_url,
                turn_label="Updated observation",
            ),
        }
    )
