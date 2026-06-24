"""Collect teacher-generated tau* trajectories from WebOSGym."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymClient
from WebOSWorld.tau.runtime import (
    ObservationRecorder,
    append_assistant_to_api_history,
    append_observation_to_api_history,
    append_teacher_guidance_to_system_prompt,
    api_observation_content,
    canonicalize_assistant_for_pr451_sft,
    computer_use_tool_calls_to_server_actions,
    image_size,
    image_to_data_url,
    tau_tool_observation_message,
)
from WebOSWorld.tau.teacher_client import (
    TauTeacherClient,
    default_base_url_for_provider,
    default_model_for_provider,
    resolve_qwen_tau_api_key,
)


SPREADSHEET_RETRY_PRECISION_GUIDANCE = """You are completing spreadsheet tasks where the final state may be checked exactly.

Before acting, convert the instruction into a small checklist of required cell ranges, value types, formatting or styling properties, formulas or displayed values, rounding, spacing, unit requirements, and cells or regions that must remain unchanged.

While working:
- Treat words such as rate, ratio, difference, format, style, fill, font, numeric value, displayed text, unit, and rounding as precise requirements.
- Prefer stable cell-by-cell edits or clearly bounded range edits. If a multi-cell paste, tab/newline entry, or menu action does not visibly work, stop repeating it and switch to a simpler method.
- Preserve the requested value type and display form. Numeric outputs should remain numeric unless text is explicitly requested; text or unit outputs should match the requested spelling, spacing, and rounding.
- Complete every requested output range, including secondary summary or derived-result ranges, before considering the task done.
- After each uncertain action, inspect the screenshot for actual state change. If the same action has no effect twice, choose a different route.
- Use computer_use(action=terminate, status=success) only after the final screenshot visibly satisfies the full checklist, not merely after partial progress."""


SPREADSHEET_RETRY_PRECISION_V2_GUIDANCE = """You are completing spreadsheet tasks where the final state may be checked exactly.

Before acting, build an exact target map:
- every cell or range that must change,
- the required value, formula, format, color, or displayed text,
- every nearby cell or region that must remain unchanged.

While working:
- Do not paste a multi-cell block with tabs or newlines into one selected cell unless you immediately verify every target cell was populated correctly. Prefer one-cell-at-a-time entry for small ranges.
- For format and style tasks, preserve the underlying value unless the instruction explicitly asks to change the value. Treat selection, value entry, and formatting as separate states.
- For exact display requirements such as fixed decimals, units, spacing, or suffixes, numeric correctness is not enough. Use formatting or TEXT-style formulas so the visible cell text matches exactly.
- For color and fill tasks, verify both positives and negatives: every target cell has the requested style, and no non-target adjacent cell was changed.
- If a click, menu, dialog, name-box, or selection route fails twice or produces no visible state change, stop that route and switch strategy. Do not repeat the same coordinate or same UI action loop.
- If the task appears complete, call computer_use(action=terminate, status=success) immediately. Never write a plain-text completion marker, and never use Enter or Return as a substitute for termination.
- Tool arguments must follow the schema exactly. Coordinates must be JSON arrays of two integers, for example [65, 80], never quoted strings like "[65, 80]"."""


TEACHER_GUIDANCE_BY_ID = {
    "spreadsheet_retry_precision_v1": SPREADSHEET_RETRY_PRECISION_GUIDANCE,
    "spreadsheet_retry_precision_v2": SPREADSHEET_RETRY_PRECISION_V2_GUIDANCE,
}


class WebGymTauTrajectory(BaseModel):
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


class WebGymTauCollector:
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
        top_p: float = 1.0,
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
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.include_a11y = bool(include_a11y)
        self.observation_recorder = ObservationRecorder(output_dir)

    async def collect_task(
        self,
        *,
        prompt_uid: str,
        task_id: str,
        instruction: str,
        request_id: int | None = None,
    ) -> WebGymTauTrajectory:
        request_id = int(request_id if request_id is not None else time.time_ns() % 1_000_000_000)
        start_response = await self.webgym_client.start(
            request_id=request_id,
            task_id=task_id,
            include_a11y=self.include_a11y,
        )
        initial_image_ref, initial_image_data_url = self.observation_recorder.record(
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
        screen_width, screen_height = image_size(getattr(start_response, "image", None))

        for turn_index in range(1, self.max_turns + 1):
            assistant, _ = self.qwen_client.complete(
                messages=deepcopy(api_messages),
                tools=self.tool_schemas,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            tau_messages.append(canonicalize_assistant_for_pr451_sft(assistant))

            tool_calls = assistant.get("tool_calls") or []
            if not tool_calls:
                termination_reason = "assistant_no_tool_call"
                break

            api_tool_call_ids = append_assistant_to_api_history(api_messages, assistant, turn_index)
            server_actions, action_payloads, cursor_x, cursor_y = computer_use_tool_calls_to_server_actions(
                tool_calls,
                screen_width=screen_width,
                screen_height=screen_height,
                cursor_x=cursor_x,
                cursor_y=cursor_y,
            )
            trajectory_actions.append(action_payloads)

            action_response = await self.webgym_client.action(
                request_id=request_id,
                task_id=task_id,
                include_a11y=self.include_a11y,
                actions=server_actions,
            )
            action_types = {action["action_type"] for action in action_payloads}
            if action_types & {"DONE", "FAIL"}:
                terminated = True
                termination_reason = "model_done" if "DONE" in action_types else "model_fail"
                reward = await self.webgym_client.reward(request_id=request_id, task_id=task_id)
                break

            image_ref, image_data_url = self.observation_recorder.record(
                prompt_uid=prompt_uid,
                turn_index=turn_index,
                image=getattr(action_response, "image", None),
                suffix="after_action",
            )
            tau_messages.append(tau_tool_observation_message(getattr(action_response, "text", None), image_ref))
            next_width, next_height = image_size(getattr(action_response, "image", None))
            if next_width > 0 and next_height > 0:
                screen_width, screen_height = next_width, next_height
            append_observation_to_api_history(
                api_messages,
                tool_call_ids=api_tool_call_ids,
                observation_text=getattr(action_response, "text", None),
                image_data_url=image_data_url,
            )

        if reward is None:
            reward = await self.webgym_client.reward(request_id=request_id, task_id=task_id)

        return WebGymTauTrajectory(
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

    def collect_task_sync(self, **kwargs: Any) -> WebGymTauTrajectory:
        return asyncio.run(self.collect_task(**kwargs))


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


def write_trajectory_outputs(results: list[WebGymTauTrajectory], output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_path / "tau_trajectories.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.model_dump(), ensure_ascii=False) + "\n")
    review_path = output_path / "review.md"
    with review_path.open("w", encoding="utf-8") as handle:
        handle.write("# Tau Smoke Review\n\n")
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
    parser = argparse.ArgumentParser(description="Collect WebOSGym tau* trajectories from a teacher model.")
    parser.add_argument("--env-file", default="/NHNHOME/OSWorld/.env")
    parser.add_argument("--provider", choices=["dashscope", "sglang"], default="dashscope")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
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
    parser.add_argument("--output-dir", default="/NHNHOME/OSWorld/.tmp/tau_smoke")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=1.0)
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
    api_key = resolve_qwen_tau_api_key(provider=args.provider, api_key=args.api_key, env_file=args.env_file)
    base_url = args.base_url or default_base_url_for_provider(args.provider)
    model = args.model or default_model_for_provider(args.provider)
    qwen_client = TauTeacherClient(provider=args.provider, api_key=api_key, base_url=base_url, model=model)
    webgym_client = WebOsGymClient(base_url=args.webgym_base_url, timeout=90.0)
    collector = WebGymTauCollector(
        qwen_client=qwen_client,
        webgym_client=webgym_client,
        system_prompt=Path(args.system_prompt_path).read_text(encoding="utf-8"),
        tool_schemas=load_tool_schemas(args.tool_config),
        teacher_guidance=TEACHER_GUIDANCE_BY_ID.get(args.teacher_guidance_id),
        max_turns=args.max_turns,
        temperature=args.temperature,
        top_p=args.top_p,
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
