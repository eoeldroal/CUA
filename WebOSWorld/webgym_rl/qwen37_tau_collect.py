"""Collect small Qwen3.7-Max tau* trajectories from WebOSGym."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymClient
from verl.tools.web_osgym_tool import WebOsGymAction
from WebOSWorld.webgym_rl.qwen37_tau_client import (
    DEFAULT_QWEN37_BASE_URL,
    DEFAULT_QWEN37_MODEL,
    Qwen37TauClient,
    load_dashscope_api_key,
)


SPREADSHEET_RETRY_PRECISION_GUIDANCE = """You are completing spreadsheet tasks where the final state may be checked exactly.

Before acting, convert the instruction into a small checklist of required cell ranges, value types, formatting or styling properties, formulas or displayed values, rounding, spacing, unit requirements, and cells or regions that must remain unchanged.

While working:
- Treat words such as rate, ratio, difference, format, style, fill, font, numeric value, displayed text, unit, and rounding as precise requirements.
- Prefer stable cell-by-cell edits or clearly bounded range edits. If a multi-cell paste, tab/newline entry, or menu action does not visibly work, stop repeating it and switch to a simpler method.
- Preserve the requested value type and display form. Numeric outputs should remain numeric unless text is explicitly requested; text or unit outputs should match the requested spelling, spacing, and rounding.
- Complete every requested output range, including secondary summary or derived-result ranges, before considering the task done.
- After each uncertain action, inspect the screenshot for actual state change. If the same action has no effect twice, choose a different route.
- Call DONE only after the final screenshot visibly satisfies the full checklist, not merely after partial progress."""


TEACHER_GUIDANCE_BY_ID = {
    "spreadsheet_retry_precision_v1": SPREADSHEET_RETRY_PRECISION_GUIDANCE,
}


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


class Qwen37TauTrajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_uid: str
    task_id: str
    instruction: str
    request_id: int
    tau_messages: list[dict[str, Any]]
    actions: list[list[dict[str, Any]]] = Field(default_factory=list)
    reward: float | None = None
    terminated: bool = False
    termination_reason: str | None = None

    @field_validator("prompt_uid", "task_id", "instruction")
    @classmethod
    def _strip_required_strings(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("required string fields must not be empty")
        return value


class Qwen37WebGymTauCollector:
    """Run a short teacher-driven WebOSGym trajectory and return tau* messages."""

    def __init__(
        self,
        *,
        qwen_client: Any,
        webgym_client: WebOsGymClient,
        system_prompt: str,
        tool_schemas: list[dict[str, Any]],
        teacher_guidance: str | None = None,
        max_turns: int = 3,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        include_a11y: bool = False,
        output_dir: str | Path | None = None,
    ):
        self.qwen_client = qwen_client
        self.webgym_client = webgym_client
        self.system_prompt = system_prompt
        self.api_system_prompt = append_teacher_guidance_to_system_prompt(system_prompt, teacher_guidance)
        self.tool_schemas = tool_schemas
        self.max_turns = int(max_turns)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.include_a11y = bool(include_a11y)
        self.output_dir = Path(output_dir) if output_dir is not None else None

    async def collect_task(
        self,
        *,
        prompt_uid: str,
        task_id: str,
        instruction: str,
        request_id: int | None = None,
    ) -> Qwen37TauTrajectory:
        request_id = int(request_id if request_id is not None else time.time_ns() % 1_000_000_000)
        start_response = await self.webgym_client.start(
            request_id=request_id,
            task_id=task_id,
            include_a11y=self.include_a11y,
        )
        initial_image_ref, initial_image_data_url = self._record_observation_image(
            prompt_uid=prompt_uid,
            turn_index=0,
            image=getattr(start_response, "image", None),
            suffix="initial",
        )

        tau_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": instruction},
            tau_tool_observation_message(getattr(start_response, "text", None), initial_image_ref),
        ]
        api_messages = [
            {"role": "system", "content": self.api_system_prompt},
            {
                "role": "user",
                "content": api_observation_content(
                    instruction=instruction,
                    observation_text=getattr(start_response, "text", None),
                    image_data_url=initial_image_data_url,
                    turn_label="Initial observation",
                ),
            },
        ]

        trajectory_actions: list[list[dict[str, Any]]] = []
        terminated = False
        termination_reason = None
        reward = None
        cursor_x = None
        cursor_y = None
        screen_width, screen_height = self._image_size(getattr(start_response, "image", None))

        for turn_index in range(1, self.max_turns + 1):
            assistant, _ = self.qwen_client.complete(
                messages=deepcopy(api_messages),
                tools=self.tool_schemas,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            tau_messages.append(assistant)

            tool_calls = assistant.get("tool_calls") or []
            if not tool_calls:
                termination_reason = "assistant_no_tool_call"
                break

            api_tool_call_ids = self._append_assistant_to_api_history(api_messages, assistant, turn_index)
            actions = tool_calls_to_webgym_actions(tool_calls)
            action_payloads = [action.model_dump(exclude_none=True) for action in actions]
            trajectory_actions.append(action_payloads)
            server_actions, cursor_x, cursor_y = scale_actions_to_screen(
                actions,
                screen_width=screen_width,
                screen_height=screen_height,
                cursor_x=cursor_x,
                cursor_y=cursor_y,
            )

            action_response = await self.webgym_client.action(
                request_id=request_id,
                task_id=task_id,
                include_a11y=self.include_a11y,
                actions=server_actions,
            )
            action_types = {action.action_type for action in actions}
            if action_types & {"DONE", "FAIL"}:
                terminated = True
                termination_reason = "model_done" if "DONE" in action_types else "model_fail"
                reward = await self.webgym_client.reward(request_id=request_id, task_id=task_id)
                break

            image_ref, image_data_url = self._record_observation_image(
                prompt_uid=prompt_uid,
                turn_index=turn_index,
                image=getattr(action_response, "image", None),
                suffix="after_action",
            )
            tau_messages.append(tau_tool_observation_message(getattr(action_response, "text", None), image_ref))
            next_width, next_height = self._image_size(getattr(action_response, "image", None))
            if next_width > 0 and next_height > 0:
                screen_width, screen_height = next_width, next_height
            self._append_observation_to_api_history(
                api_messages,
                tool_call_ids=api_tool_call_ids,
                observation_text=getattr(action_response, "text", None),
                image_data_url=image_data_url,
            )

        if reward is None:
            reward = await self.webgym_client.reward(request_id=request_id, task_id=task_id)

        return Qwen37TauTrajectory(
            prompt_uid=prompt_uid,
            task_id=task_id,
            instruction=instruction,
            request_id=request_id,
            tau_messages=tau_messages,
            actions=trajectory_actions,
            reward=reward,
            terminated=terminated,
            termination_reason=termination_reason,
        )

    def collect_task_sync(self, **kwargs: Any) -> Qwen37TauTrajectory:
        return asyncio.run(self.collect_task(**kwargs))

    @staticmethod
    def _image_size(image: Image.Image | None) -> tuple[int, int]:
        size = getattr(image, "size", None)
        if not size or len(size) != 2:
            return 1000, 1000
        return int(size[0]), int(size[1])

    def _record_observation_image(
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

    @staticmethod
    def _append_assistant_to_api_history(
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
        api_message = {
            "role": "assistant",
            "content": assistant.get("content") or "",
            "tool_calls": api_tool_calls,
        }
        api_messages.append(api_message)
        return tool_call_ids

    @staticmethod
    def _append_observation_to_api_history(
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


def load_tool_schemas(tool_config_path: str | Path) -> list[dict[str, Any]]:
    with Path(tool_config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return [dict(tool["tool_schema"]) for tool in config["tools"]]


def load_tasks(task_file: str | Path, *, task_ids: list[str] | None = None, limit: int = 2) -> list[dict[str, Any]]:
    selected = set(task_ids or [])
    tasks: list[dict[str, Any]] = []
    with Path(task_file).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if selected and row.get("task_id") not in selected:
                continue
            tasks.append(row)
            if not selected and len(tasks) >= limit:
                break
    if selected:
        found = {task["task_id"] for task in tasks}
        missing = selected - found
        if missing:
            raise ValueError(f"task ids not found in {task_file}: {sorted(missing)}")
    return tasks[:limit] if not selected else tasks


def write_trajectory_outputs(results: list[Qwen37TauTrajectory], output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_path / "tau_trajectories.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.model_dump(), ensure_ascii=False) + "\n")
    review_path = output_path / "review.md"
    with review_path.open("w", encoding="utf-8") as handle:
        handle.write("# Qwen3.7 Tau Smoke Review\n\n")
        for result in results:
            handle.write(f"## {result.prompt_uid}\n\n")
            handle.write(f"- task_id: `{result.task_id}`\n")
            handle.write(f"- instruction: {result.instruction}\n")
            handle.write(f"- reward: {result.reward}\n")
            handle.write(f"- terminated: {result.terminated} ({result.termination_reason})\n")
            handle.write(f"- actions: `{json.dumps(result.actions, ensure_ascii=False)}`\n\n")
            for idx, message in enumerate(result.tau_messages):
                role = message.get("role")
                handle.write(f"### message {idx}: {role}\n\n")
                if role == "assistant":
                    reasoning = message.get("reasoning_content") or ""
                    tool_calls_json = json.dumps(message.get("tool_calls") or [], ensure_ascii=False)
                    handle.write(f"- reasoning_len: {len(reasoning)}\n")
                    handle.write(f"- content: {message.get('content')!r}\n")
                    handle.write(f"- tool_calls: `{tool_calls_json}`\n\n")
                elif role == "tool" and isinstance(message.get("content"), list):
                    for item in message["content"]:
                        if item.get("type") == "image":
                            handle.write(f"![observation]({item.get('image')})\n\n")
                        elif item.get("type") == "text":
                            handle.write(f"{item.get('text')}\n\n")
                else:
                    content = message.get("content")
                    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                    handle.write(f"{text}\n\n")
    return jsonl_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a tiny Qwen3.7-Max WebOSGym tau* smoke dataset.")
    parser.add_argument("--env-file", default="/NHNHOME/OSWorld/.env")
    parser.add_argument("--base-url", default=DEFAULT_QWEN37_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_QWEN37_MODEL)
    parser.add_argument("--webgym-base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument(
        "--tool-config",
        default="/NHNHOME/OSWorld/WebOSWorld/config/tool_config/webgym_rl_tool_config.yaml",
    )
    parser.add_argument(
        "--system-prompt-path",
        default="/NHNHOME/OSWorld/WebOSWorld/webgym_rl/system_prompt_webgym_rl_action_named.txt",
    )
    parser.add_argument("--output-dir", default="/NHNHOME/OSWorld/.tmp/qwen37_tau_smoke")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--teacher-guidance-id",
        choices=sorted(TEACHER_GUIDANCE_BY_ID),
        default=None,
        help="Append collection-only teacher guidance to the API system prompt. It is not saved in tau_messages.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_dashscope_api_key(env_file=args.env_file)
    qwen_client = Qwen37TauClient(api_key=api_key, base_url=args.base_url, model=args.model)
    webgym_client = WebOsGymClient(base_url=args.webgym_base_url, timeout=90.0)
    collector = Qwen37WebGymTauCollector(
        qwen_client=qwen_client,
        webgym_client=webgym_client,
        system_prompt=Path(args.system_prompt_path).read_text(encoding="utf-8"),
        tool_schemas=load_tool_schemas(args.tool_config),
        teacher_guidance=TEACHER_GUIDANCE_BY_ID.get(args.teacher_guidance_id),
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        output_dir=output_dir,
    )
    tasks = load_tasks(args.task_file, task_ids=args.task_id or None, limit=args.limit)
    results = []
    for index, task in enumerate(tasks):
        prompt_uid = f"tau_smoke_{task['task_id']}"
        result = collector.collect_task_sync(
            prompt_uid=prompt_uid,
            task_id=task["task_id"],
            instruction=task["instruction"],
            request_id=int(time.time_ns() % 1_000_000_000) + index,
        )
        results.append(result)
        print(
            json.dumps(
                {
                    "prompt_uid": result.prompt_uid,
                    "task_id": result.task_id,
                    "reward": result.reward,
                    "terminated": result.terminated,
                    "termination_reason": result.termination_reason,
                    "actions": result.actions,
                    "assistant_turns": sum(1 for message in result.tau_messages if message.get("role") == "assistant"),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            flush=True,
        )
    jsonl_path = write_trajectory_outputs(results, output_dir)
    print(json.dumps({"jsonl_path": str(jsonl_path), "review_path": str(output_dir / "review.md")}, sort_keys=True))


if __name__ == "__main__":
    main()
