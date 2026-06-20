"""Advisor-distilled tau* collection utilities.

This module is intentionally separate from the Qwen-only tau collection path in
``tau_collect.py``. Opus/Claude can advise the collection process, but trainable
``tau_messages`` must contain only the final Qwen-authored assistant messages.
"""

from __future__ import annotations

import asyncio
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymClient
from WebOSWorld.tau.runtime import (
    ObservationRecorder,
    append_assistant_to_api_history,
    append_observation_to_api_history,
    append_teacher_guidance_to_system_prompt,
    api_observation_content,
    image_size,
    scale_actions_to_screen,
    tau_tool_observation_message,
    tool_calls_to_webgym_actions,
)
from WebOSWorld.tau.tau_collect import (
    WebGymTauTrajectory,
)


class AdvisorTurnTrace(BaseModel):
    """Audit trace for one advisor-assisted turn."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=1)
    qwen_draft: dict[str, Any]
    advisor_advice: str
    qwen_final: dict[str, Any]

    @field_validator("advisor_advice")
    @classmethod
    def _require_non_empty_advice(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("advisor advice must not be empty")
        return value


class AdvisorDistilledTauResult(BaseModel):
    """Collection result with trainable tau and non-trainable advisor trace separated."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    trajectory: WebGymTauTrajectory
    advisor_traces: list[AdvisorTurnTrace] = Field(default_factory=list)


class AdvisorCallPolicy(BaseModel):
    """Deterministic advisor cadence for expensive trajectory review calls."""

    model_config = ConfigDict(extra="forbid")

    first_turn: int = Field(default=3, ge=1)
    interval: int = Field(default=5, ge=1)

    def should_call(self, turn_index: int) -> bool:
        turn_index = int(turn_index)
        return turn_index >= self.first_turn and (turn_index - self.first_turn) % self.interval == 0


def build_qwen_advice_messages(
    *,
    api_messages: list[dict[str, Any]],
    qwen_draft: dict[str, Any],
    advisor_advice: str,
    image_data_url: str | None,
) -> list[dict[str, Any]]:
    """Append private correction notes to a temporary Qwen final-action prompt."""

    draft_summary = {
        "role": qwen_draft.get("role", "assistant"),
        "content": qwen_draft.get("content") or "",
        "reasoning_content": qwen_draft.get("reasoning_content"),
        "tool_calls": qwen_draft.get("tool_calls") or [],
    }
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Previous Qwen draft, for retry context only:\n"
                f"{json.dumps(draft_summary, ensure_ascii=False)}\n\n"
                "Private correction notes:\n"
                f"{advisor_advice.strip()}\n\n"
                "Use these notes silently to produce your own reasoning_content and exactly one valid tool call. "
                "Do not mention these notes, external feedback, or the retry context in your response. "
                "Do not copy the notes verbatim. Call DONE only if the task is visibly complete."
            ),
        }
    ]
    if image_data_url:
        content.append({"type": "image_url", "image_url": {"url": image_data_url}})
    return deepcopy(api_messages) + [{"role": "user", "content": content}]


class AdvisorDistilledTauCollector:
    """Collect tau* with an external advisor while keeping Qwen as final author."""

    def __init__(
        self,
        *,
        qwen_client: Any,
        advisor_client: Any,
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
        advisor_first_turn: int = 3,
        advisor_interval: int = 5,
    ):
        self.qwen_client = qwen_client
        self.advisor_client = advisor_client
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
        self.advisor_call_policy = AdvisorCallPolicy(first_turn=advisor_first_turn, interval=advisor_interval)

    async def collect_task(
        self,
        *,
        prompt_uid: str,
        task_id: str,
        instruction: str,
        request_id: int | None = None,
    ) -> AdvisorDistilledTauResult:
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

        advisor_traces: list[AdvisorTurnTrace] = []
        trajectory_actions: list[list[dict[str, Any]]] = []
        terminated = False
        termination_reason = None
        reward = None
        cursor_x = None
        cursor_y = None
        screen_width, screen_height = image_size(getattr(start_response, "image", None))
        current_observation_text = getattr(start_response, "text", None)
        current_image_data_url = initial_image_data_url
        advisor_observations: list[dict[str, Any]] = [
            {
                "turn_index": 0,
                "observation_text": current_observation_text,
                "image_data_url": initial_image_data_url,
            }
        ]

        for turn_index in range(1, self.max_turns + 1):
            qwen_draft, _ = self.qwen_client.complete(
                messages=deepcopy(api_messages),
                tools=self.tool_schemas,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            assistant = qwen_draft
            if self.advisor_call_policy.should_call(turn_index):
                advisor_advice = self.advisor_client.advise(
                    task_id=task_id,
                    instruction=instruction,
                    trajectory_messages=deepcopy(tau_messages),
                    trajectory_actions=deepcopy(trajectory_actions),
                    observations=deepcopy(advisor_observations),
                    qwen_draft=deepcopy(qwen_draft),
                )
                assistant, _ = self.qwen_client.complete(
                    messages=build_qwen_advice_messages(
                        api_messages=api_messages,
                        qwen_draft=qwen_draft,
                        advisor_advice=advisor_advice,
                        image_data_url=current_image_data_url,
                    ),
                    tools=self.tool_schemas,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                )
                advisor_traces.append(
                    AdvisorTurnTrace(
                        turn_index=turn_index,
                        qwen_draft=deepcopy(qwen_draft),
                        advisor_advice=advisor_advice,
                        qwen_final=deepcopy(assistant),
                    )
                )

            tau_messages.append(assistant)
            tool_calls = assistant.get("tool_calls") or []
            if not tool_calls:
                termination_reason = "assistant_no_tool_call"
                break

            api_tool_call_ids = append_assistant_to_api_history(api_messages, assistant, turn_index)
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
            current_observation_text = getattr(action_response, "text", None)
            current_image_data_url = image_data_url
            advisor_observations.append(
                {
                    "turn_index": turn_index,
                    "observation_text": current_observation_text,
                    "image_data_url": current_image_data_url,
                }
            )
            append_observation_to_api_history(
                api_messages,
                tool_call_ids=api_tool_call_ids,
                observation_text=current_observation_text,
                image_data_url=current_image_data_url,
            )

        if reward is None:
            reward = await self.webgym_client.reward(request_id=request_id, task_id=task_id)

        trajectory = WebGymTauTrajectory(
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
        return AdvisorDistilledTauResult(trajectory=trajectory, advisor_traces=advisor_traces)

    def collect_task_sync(self, **kwargs: Any) -> AdvisorDistilledTauResult:
        return asyncio.run(self.collect_task(**kwargs))
