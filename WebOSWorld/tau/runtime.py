"""Shared WebOSGym tau* collection runtime helpers."""

from __future__ import annotations

import base64
import json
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
    text_parts.append("Call exactly one action tool. Call DONE only when the task is complete.")
    content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(text_parts)}]
    if image_data_url:
        content.append({"type": "image_url", "image_url": {"url": image_data_url}})
    return content


def tool_calls_to_webgym_actions(tool_calls: list[dict[str, Any]]) -> list[WebOsGymAction]:
    actions: list[WebOsGymAction] = []
    for tool_call in tool_calls:
        function = tool_call.get("function")
        if not isinstance(function, dict):
            raise ValueError("tool_call.function must be a dict")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("tool_call.function.name must be a non-empty string")
        arguments = function.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise ValueError(f"tool_call arguments for {name!r} must be a dict")
        actions.append(WebOsGymAction(action_type=name, **arguments))
    return actions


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


def scale_actions_to_screen(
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
            elif action_type == "CLICK" and cursor_x is not None and cursor_y is not None:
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
        scaled.append(WebOsGymAction(**payload))
    return scaled, cursor_x, cursor_y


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
