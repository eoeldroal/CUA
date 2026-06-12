from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.utils.chat_template import apply_chat_template
from verl.utils.py_functional import convert_nested_value_to_list_recursive
from verl.utils.tokenizer import normalize_token_ids


_ALLOWED_TAU_MESSAGE_ROLES = frozenset({"system", "user", "assistant", "tool"})


class HptSftPayload(BaseModel):
    """Minimal queue payload for a routed tau* SFT trajectory."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    prompt_uid: str = Field(min_length=1)
    messages: list[dict[str, Any]]

    @field_validator("prompt_uid")
    @classmethod
    def _strip_prompt_uid(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt_uid must not be empty")
        return value

    @field_validator("messages", mode="before")
    @classmethod
    def _normalize_messages(cls, value: Any) -> Any:
        return convert_nested_value_to_list_recursive(value)

    @field_validator("messages")
    @classmethod
    def _validate_messages(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not value:
            raise ValueError("messages must not be empty")
        for index, message in enumerate(value):
            if not isinstance(message, dict):
                raise ValueError(f"messages[{index}] must be a dict")
            role = message.get("role")
            if role not in _ALLOWED_TAU_MESSAGE_ROLES:
                raise ValueError(
                    f"messages[{index}].role must be one of {sorted(_ALLOWED_TAU_MESSAGE_ROLES)}, got {role!r}"
                )
            if "content" not in message:
                raise ValueError(f"messages[{index}] is missing content")
        return value

    @model_validator(mode="after")
    def _require_supervised_assistant(self) -> HptSftPayload:
        if not any(message.get("role") == "assistant" for message in self.messages):
            raise ValueError("tau* messages must contain at least one assistant message")
        return self


class HptTauStore:
    """Lookup table from prompt_uid to validated tau* SFT payload."""

    def __init__(self, payloads: dict[str, HptSftPayload]):
        self._payloads = dict(payloads)

    @classmethod
    def from_parquet(cls, path: str | Path, *, messages_key: str = "tau_messages") -> HptTauStore:
        messages_key = messages_key.strip()
        if not messages_key:
            raise ValueError("tau* messages_key must not be empty")
        dataframe = pd.read_parquet(path)
        required_columns = {"prompt_uid", messages_key}
        missing_columns = required_columns - set(dataframe.columns)
        if missing_columns:
            raise ValueError(f"tau* parquet is missing required columns: {sorted(missing_columns)}")

        duplicate_mask = dataframe["prompt_uid"].duplicated(keep=False)
        if duplicate_mask.any():
            duplicate_list = ", ".join(sorted(str(value) for value in dataframe.loc[duplicate_mask, "prompt_uid"].unique()))
            raise ValueError(f"Duplicate tau* prompt_uid values found: {duplicate_list}")

        payloads: dict[str, HptSftPayload] = {}
        for row in dataframe[["prompt_uid", messages_key]].to_dict(orient="records"):
            messages = row[messages_key]
            if _is_missing_tau_messages(messages):
                continue
            payload = HptSftPayload.model_validate({"prompt_uid": row["prompt_uid"], "messages": messages})
            payloads[payload.prompt_uid] = payload

        return cls(payloads)

    def get(self, prompt_uid: str) -> HptSftPayload | None:
        return self._payloads.get(prompt_uid)

    def __getitem__(self, prompt_uid: str) -> HptSftPayload:
        return self._payloads[prompt_uid]

    def __contains__(self, prompt_uid: object) -> bool:
        return prompt_uid in self._payloads

    def __len__(self) -> int:
        return len(self._payloads)


def _is_missing_tau_messages(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, list | tuple) and len(value) == 0:
        return True
    if hasattr(value, "tolist") and not isinstance(value, dict | str | bytes):
        listed = value.tolist()
        if isinstance(listed, list) and len(listed) == 0:
            return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


class HptTauToAgentLoopOutputAdapter:
    """Convert a validated tau* transcript into the existing AgentLoopOutput contract."""

    def __init__(
        self,
        tokenizer,
        *,
        tools: list[dict[str, Any]] | None = None,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
    ):
        self.tokenizer = tokenizer
        self.tools = tools
        self.apply_chat_template_kwargs = dict(apply_chat_template_kwargs or {})

    def to_agent_loop_output(self, payload: HptSftPayload) -> AgentLoopOutput:
        messages = payload.messages
        first_assistant_idx = self._first_assistant_index(messages)
        if first_assistant_idx <= 0:
            raise ValueError("tau* messages must contain context before the first assistant target")

        prompt_messages = messages[:first_assistant_idx]
        prompt_ids = self._tokenize(prompt_messages, add_generation_prompt=True)
        running_ids = self._tokenize(messages[: first_assistant_idx + 1], add_generation_prompt=False)
        if running_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("tau* assistant target does not share the tokenized prompt prefix")

        response_ids = running_ids[len(prompt_ids) :]
        response_mask = [1] * len(response_ids)

        for message_index in range(first_assistant_idx + 1, len(messages)):
            next_running_ids = self._tokenize(messages[: message_index + 1], add_generation_prompt=False)
            if next_running_ids[: len(running_ids)] != running_ids:
                raise ValueError(f"tau* tokenization is not prefix-stable at message index {message_index}")
            segment = next_running_ids[len(running_ids) :]
            response_ids.extend(segment)
            response_mask.extend(self._response_mask_for_segment(messages, message_index, segment))
            running_ids = next_running_ids

        if len(response_ids) != len(response_mask):
            raise ValueError(
                f"tau* adapter produced misaligned response_ids and response_mask: "
                f"{len(response_ids)} != {len(response_mask)}"
            )
        if sum(response_mask) <= 0:
            raise ValueError("tau* adapter produced no supervised assistant tokens")

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=None,
            multi_modal_data=self._extract_multi_modal_data(messages),
            reward_score=None,
            num_turns=len(messages),
            metrics=AgentLoopMetrics(),
            extra_fields={"hpt_prompt_uid": payload.prompt_uid},
        )

    @staticmethod
    def _first_assistant_index(messages: list[dict[str, Any]]) -> int:
        for index, message in enumerate(messages):
            if message.get("role") == "assistant":
                return index
        raise ValueError("tau* messages must contain at least one assistant message")

    def _tokenize(self, messages: list[dict[str, Any]], *, add_generation_prompt: bool) -> list[int]:
        tokenized = apply_chat_template(
            self.tokenizer,
            messages,
            tools=self.tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            **self.apply_chat_template_kwargs,
        )
        return [int(token_id) for token_id in normalize_token_ids(tokenized)]

    def _response_mask_for_segment(
        self,
        messages: list[dict[str, Any]],
        message_index: int,
        segment: list[int],
    ) -> list[int]:
        if messages[message_index].get("role") != "assistant":
            return [0] * len(segment)

        previous_messages = messages[:message_index]
        previous_ids = self._tokenize(previous_messages, add_generation_prompt=False)
        previous_with_generation = self._tokenize(previous_messages, add_generation_prompt=True)
        if previous_with_generation[: len(previous_ids)] != previous_ids:
            raise ValueError(f"tau* generation prompt is not prefix-stable at message index {message_index}")
        generation_prompt_len = len(previous_with_generation) - len(previous_ids)
        if generation_prompt_len > len(segment):
            raise ValueError(
                f"tau* assistant segment shorter than generation prompt at message index {message_index}: "
                f"segment={len(segment)} generation_prompt={generation_prompt_len}"
            )
        return [0] * generation_prompt_len + [1] * (len(segment) - generation_prompt_len)

    @staticmethod
    def _extract_multi_modal_data(messages: list[dict[str, Any]]) -> dict[str, list[Any]]:
        images: list[Any] = []
        videos: list[Any] = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "image":
                    images.append(item.get("image", {key: value for key, value in item.items() if key != "type"}))
                elif item_type == "video":
                    videos.append(item.get("video", {key: value for key, value in item.items() if key != "type"}))

        multi_modal_data: dict[str, list[Any]] = {}
        if images:
            multi_modal_data["images"] = images
        if videos:
            multi_modal_data["videos"] = videos
        return multi_modal_data
