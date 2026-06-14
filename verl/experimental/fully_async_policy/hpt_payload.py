from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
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
            duplicate_values = dataframe.loc[duplicate_mask, "prompt_uid"].unique()
            duplicate_list = ", ".join(sorted(str(value) for value in duplicate_values))
            raise ValueError(f"Duplicate tau* prompt_uid values found: {duplicate_list}")

        payloads: dict[str, HptSftPayload] = {}
        for row in dataframe[["prompt_uid", messages_key]].to_dict(orient="records"):
            messages = _decode_tau_messages(row[messages_key], prompt_uid=str(row["prompt_uid"]))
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
    if isinstance(value, str) and not value.strip():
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


def _decode_tau_messages(value: Any, *, prompt_uid: str) -> Any:
    if not isinstance(value, str):
        return value
    if not value.strip():
        return value

    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON tau* messages for prompt_uid={prompt_uid!r}: {exc.msg}") from exc

    if not isinstance(decoded, list):
        raise ValueError(
            "JSON tau* messages must decode to a list of message dicts "
            f"for prompt_uid={prompt_uid!r}, got {type(decoded).__name__}."
        )
    return decoded


class _FastProcessorTokenizationUnavailable(Exception):
    """Raised when a processor does not expose enough structure for safe token cache reconstruction."""


class _ProcessorPrefixTokenCache:
    """Cheap prefix token cache backed by one verified full multimodal processor call."""

    def __init__(self, adapter: "HptTauToAgentLoopOutputAdapter", messages: list[dict[str, Any]]):
        self.adapter = adapter
        self.messages = messages
        self._cache: dict[tuple[int, bool], list[int]] = {}

        raw_full = adapter._render_template(adapter.processor, messages, add_generation_prompt=False)
        model_inputs = adapter._processor_call(raw_full, messages)
        self.full_ids = [int(token_id) for token_id in normalize_token_ids(model_inputs["input_ids"])]
        self.multi_modal_inputs = self._extract_cached_multi_modal_inputs(model_inputs)
        self.image_counts = self._expansion_counts(
            model_inputs,
            grid_key="image_grid_thw",
            expected_count=len(adapter._extract_multi_modal_data(messages).get("images", [])),
        )
        self.video_counts = self._expansion_counts(
            model_inputs,
            grid_key="video_grid_thw",
            expected_count=len(adapter._extract_multi_modal_data(messages).get("videos", [])),
        )

        expanded_full = self._expand_raw_template(raw_full, require_all=True)
        if expanded_full != self.full_ids:
            raise _FastProcessorTokenizationUnavailable("raw template expansion does not match processor input_ids")

        self._cache[(len(messages), False)] = list(self.full_ids)

    def tokenize(self, messages: list[dict[str, Any]], *, add_generation_prompt: bool) -> list[int]:
        prefix_len = len(messages)
        if self.messages[:prefix_len] != messages:
            raise ValueError("processor token cache can only tokenize prefixes of the active tau* messages")
        key = (prefix_len, bool(add_generation_prompt))
        if key not in self._cache:
            raw_prompt = self.adapter._render_template(
                self.adapter.processor,
                messages,
                add_generation_prompt=add_generation_prompt,
            )
            self._cache[key] = self._expand_raw_template(raw_prompt, require_all=False)
        return list(self._cache[key])

    def _expansion_counts(self, model_inputs: Any, *, grid_key: str, expected_count: int) -> list[int]:
        if expected_count <= 0:
            return []
        grid = model_inputs.get(grid_key)
        if grid is None:
            raise _FastProcessorTokenizationUnavailable(f"processor output is missing {grid_key}")
        rows = grid.tolist() if hasattr(grid, "tolist") else grid
        if len(rows) != expected_count:
            raise _FastProcessorTokenizationUnavailable(
                f"{grid_key} row count {len(rows)} does not match payload count {expected_count}"
            )
        merge_size = int(getattr(getattr(self.adapter.processor, "image_processor", None), "merge_size", 1) or 1)
        merge_area = merge_size**2
        counts = []
        for row in rows:
            if len(row) != 3:
                raise _FastProcessorTokenizationUnavailable(f"{grid_key} row must have 3 values, got {row!r}")
            temporal, height, width = (int(value) for value in row)
            expanded = temporal * height * width
            if expanded % merge_area != 0:
                raise _FastProcessorTokenizationUnavailable(
                    f"{grid_key} expanded length {expanded} is not divisible by merge area {merge_area}"
                )
            counts.append(expanded // merge_area)
        return counts

    def _expand_raw_template(self, raw_prompt: str, *, require_all: bool) -> list[int]:
        raw_ids = self._tokenize_raw_template(raw_prompt)

        image_token_id = getattr(self.adapter.processor, "image_token_id", None)
        video_token_id = getattr(self.adapter.processor, "video_token_id", None)
        image_index = 0
        video_index = 0
        expanded_ids: list[int] = []
        for token_id in raw_ids:
            if image_token_id is not None and token_id == int(image_token_id):
                if image_index >= len(self.image_counts):
                    raise _FastProcessorTokenizationUnavailable(
                        "raw template has more image tokens than payload images"
                    )
                expanded_ids.extend([token_id] * self.image_counts[image_index])
                image_index += 1
            elif video_token_id is not None and token_id == int(video_token_id):
                if video_index >= len(self.video_counts):
                    raise _FastProcessorTokenizationUnavailable(
                        "raw template has more video tokens than payload videos"
                    )
                expanded_ids.extend([token_id] * self.video_counts[video_index])
                video_index += 1
            else:
                expanded_ids.append(token_id)

        if require_all and (image_index != len(self.image_counts) or video_index != len(self.video_counts)):
            raise _FastProcessorTokenizationUnavailable(
                "raw template did not consume all multimodal payload placeholders"
            )
        return expanded_ids

    def _tokenize_raw_template(self, raw_prompt: str) -> list[int]:
        tokenizer = getattr(self.adapter.processor, "tokenizer", None) or self.adapter.tokenizer
        if callable(tokenizer):
            tokenized = tokenizer(raw_prompt, add_special_tokens=False)
            raw_ids = tokenized["input_ids"] if isinstance(tokenized, dict) else tokenized
            return [int(token_id) for token_id in normalize_token_ids(raw_ids)]
        if hasattr(tokenizer, "_encode"):
            return [int(token_id) for token_id in tokenizer._encode(raw_prompt)]
        raise _FastProcessorTokenizationUnavailable("processor tokenizer is not callable")

    @staticmethod
    def _extract_cached_multi_modal_inputs(model_inputs: Any) -> dict[str, Any]:
        if hasattr(model_inputs, "convert_to_tensors"):
            cached = dict(model_inputs.convert_to_tensors("pt"))
        else:
            cached = dict(model_inputs)
        cached.pop("input_ids", None)
        cached.pop("attention_mask", None)
        image_grid_thw = cached.get("image_grid_thw")
        if image_grid_thw is not None and "images_seqlens" not in cached:
            if not isinstance(image_grid_thw, torch.Tensor):
                image_grid_thw = torch.as_tensor(image_grid_thw)
                cached["image_grid_thw"] = image_grid_thw
            cached["images_seqlens"] = torch.repeat_interleave(
                image_grid_thw[:, 1] * image_grid_thw[:, 2],
                image_grid_thw[:, 0],
            )
        return cached


class HptTauToAgentLoopOutputAdapter:
    """Convert a validated tau* transcript into the existing AgentLoopOutput contract."""

    def __init__(
        self,
        tokenizer,
        *,
        processor=None,
        tools: list[dict[str, Any]] | None = None,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.tools = tools
        self.apply_chat_template_kwargs = dict(apply_chat_template_kwargs or {})

    def to_agent_loop_output(self, payload: HptSftPayload) -> AgentLoopOutput:
        messages = payload.messages
        token_cache = self._build_processor_token_cache(messages) if self.processor is not None else None
        first_assistant_idx = self._first_assistant_index(messages)
        if first_assistant_idx <= 0:
            raise ValueError("tau* messages must contain context before the first assistant target")

        running_ids = self._tokenize(
            messages[: first_assistant_idx + 1],
            add_generation_prompt=False,
            token_cache=token_cache,
        )
        prompt_ids, first_response_ids = self._split_assistant_target(
            messages,
            first_assistant_idx,
            current_ids=running_ids,
            token_cache=token_cache,
        )

        response_ids = list(first_response_ids)
        response_mask = [1] * len(response_ids)

        for message_index in range(first_assistant_idx + 1, len(messages)):
            next_running_ids = self._tokenize(
                messages[: message_index + 1],
                add_generation_prompt=False,
                token_cache=token_cache,
            )
            if next_running_ids[: len(running_ids)] != running_ids:
                raise ValueError(f"tau* tokenization is not prefix-stable at message index {message_index}")
            segment = next_running_ids[len(running_ids) :]
            response_ids.extend(segment)
            response_mask.extend(self._response_mask_for_segment(messages, message_index, segment, token_cache))
            running_ids = next_running_ids

        self._validate_reconstructed_template(messages, prompt_ids, response_ids, response_mask, token_cache)

        if len(response_ids) != len(response_mask):
            raise ValueError(
                f"tau* adapter produced misaligned response_ids and response_mask: "
                f"{len(response_ids)} != {len(response_mask)}"
            )
        if sum(response_mask) <= 0:
            raise ValueError("tau* adapter produced no supervised assistant tokens")

        extra_fields = {"hpt_prompt_uid": payload.prompt_uid}
        if token_cache is not None and token_cache.multi_modal_inputs:
            extra_fields["hpt_multi_modal_inputs"] = token_cache.multi_modal_inputs

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=None,
            multi_modal_data=self._extract_multi_modal_data(messages),
            reward_score=None,
            num_turns=len(messages),
            metrics=AgentLoopMetrics(),
            extra_fields=extra_fields,
        )

    @staticmethod
    def _first_assistant_index(messages: list[dict[str, Any]]) -> int:
        for index, message in enumerate(messages):
            if message.get("role") == "assistant":
                return index
        raise ValueError("tau* messages must contain at least one assistant message")

    def _tokenize(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        token_cache: "_ProcessorPrefixTokenCache | None" = None,
    ) -> list[int]:
        if token_cache is not None:
            return token_cache.tokenize(messages, add_generation_prompt=add_generation_prompt)
        if self.processor is not None:
            return self._tokenize_with_processor(messages, add_generation_prompt=add_generation_prompt)

        return self._tokenize_with_tokenizer(messages, add_generation_prompt=add_generation_prompt)

    def _tokenize_with_processor(self, messages: list[dict[str, Any]], *, add_generation_prompt: bool) -> list[int]:
        raw_prompt = self._render_template(self.processor, messages, add_generation_prompt=add_generation_prompt)
        model_inputs = self._processor_call(raw_prompt, messages)
        return [int(token_id) for token_id in normalize_token_ids(model_inputs["input_ids"])]

    def _processor_call(self, raw_prompt: str, messages: list[dict[str, Any]]):
        if self.processor is None:
            raise ValueError("processor call requested without a processor")

        multi_modal_data = self._extract_multi_modal_data(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        if images is not None and len(images) == 0:
            images = None
        if videos is not None and len(videos) == 0:
            videos = None
        if videos is not None:
            videos, video_metadatas = zip(*videos, strict=False)
            videos, video_metadatas = list(videos), list(video_metadatas)
        else:
            video_metadatas = None
        return self.processor(
            text=[raw_prompt],
            images=images,
            videos=videos,
            video_metadata=video_metadatas,
            return_tensors="pt",
            do_sample_frames=False,
        )

    def _tokenize_with_tokenizer(self, messages: list[dict[str, Any]], *, add_generation_prompt: bool) -> list[int]:
        tokenized = apply_chat_template(
            self.tokenizer,
            messages,
            tools=self.tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            **self.apply_chat_template_kwargs,
        )
        return [int(token_id) for token_id in normalize_token_ids(tokenized)]

    def _render_template(
        self,
        processor_or_tokenizer,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
    ) -> str:
        return apply_chat_template(
            processor_or_tokenizer,
            messages,
            tools=self.tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            **self.apply_chat_template_kwargs,
        )

    def _build_processor_token_cache(self, messages: list[dict[str, Any]]) -> "_ProcessorPrefixTokenCache | None":
        if self.processor is not None:
            try:
                return _ProcessorPrefixTokenCache(self, messages)
            except _FastProcessorTokenizationUnavailable:
                return None
        return None

    def _response_mask_for_segment(
        self,
        messages: list[dict[str, Any]],
        message_index: int,
        segment: list[int],
        token_cache: "_ProcessorPrefixTokenCache | None" = None,
    ) -> list[int]:
        if messages[message_index].get("role") != "assistant":
            return [0] * len(segment)

        previous_ids = self._tokenize(
            messages[:message_index],
            add_generation_prompt=False,
            token_cache=token_cache,
        )
        current_ids = self._tokenize(
            messages[: message_index + 1],
            add_generation_prompt=False,
            token_cache=token_cache,
        )
        prompt_ids, _response_ids = self._split_assistant_target(
            messages,
            message_index,
            current_ids=current_ids,
            previous_ids=previous_ids,
            token_cache=token_cache,
        )
        context_len = len(prompt_ids) - len(previous_ids)
        if context_len < 0 or context_len > len(segment):
            raise ValueError(
                f"tau* assistant segment has invalid context length at message index {message_index}: "
                f"segment={len(segment)} context={context_len}"
            )
        return [0] * context_len + [1] * (len(segment) - context_len)

    def _split_assistant_target(
        self,
        messages: list[dict[str, Any]],
        message_index: int,
        *,
        current_ids: list[int],
        previous_ids: list[int] | None = None,
        token_cache: "_ProcessorPrefixTokenCache | None" = None,
    ) -> tuple[list[int], list[int]]:
        if messages[message_index].get("role") != "assistant":
            raise ValueError(f"tau* split requested for non-assistant message index {message_index}")

        previous_messages = messages[:message_index]
        previous_ids = list(previous_ids) if previous_ids is not None else self._tokenize(
            previous_messages,
            add_generation_prompt=False,
            token_cache=token_cache,
        )
        if current_ids[: len(previous_ids)] != previous_ids:
            raise ValueError(
                f"tau* context tokenization is not prefix-stable before assistant target at message index "
                f"{message_index}"
            )

        generation_prompt_ids = self._tokenize(
            previous_messages,
            add_generation_prompt=True,
            token_cache=token_cache,
        )
        if current_ids[: len(generation_prompt_ids)] == generation_prompt_ids and len(generation_prompt_ids) < len(
            current_ids
        ):
            split_len = len(generation_prompt_ids)
        else:
            split_len = self._common_prefix_len(generation_prompt_ids, current_ids)
            if (
                split_len <= len(previous_ids)
                or split_len >= len(current_ids)
                or not self._is_safe_generation_prompt_boundary(
                    generation_prompt_ids,
                    previous_ids=previous_ids,
                    split_len=split_len,
                )
            ):
                raise ValueError(
                    "Could not find a safe tau* assistant target split at message index "
                    f"{message_index}: previous={len(previous_ids)} "
                    f"generation_prompt={len(generation_prompt_ids)} current={len(current_ids)} "
                    f"common={split_len}."
                )

        prompt_ids = current_ids[:split_len]
        response_ids = current_ids[split_len:]
        if not response_ids:
            raise ValueError(f"tau* assistant target is empty at message index {message_index}")
        return prompt_ids, response_ids

    def _is_safe_generation_prompt_boundary(
        self,
        generation_prompt_ids: list[int],
        *,
        previous_ids: list[int],
        split_len: int,
    ) -> bool:
        continuation = generation_prompt_ids[len(previous_ids) : split_len]
        if not continuation:
            return False
        decoded = self._decode_ids(continuation)
        if decoded is None:
            return False
        return decoded.endswith((" ", "\n", "\r", "\t", ">"))

    def _decode_ids(self, token_ids: list[int]) -> str | None:
        try:
            return self.tokenizer.decode(token_ids, skip_special_tokens=False)
        except TypeError:
            try:
                return self.tokenizer.decode(token_ids)
            except Exception:
                return None
        except Exception:
            return None

    @staticmethod
    def _common_prefix_len(left: list[int], right: list[int]) -> int:
        limit = min(len(left), len(right))
        for index in range(limit):
            if left[index] != right[index]:
                return index
        return limit

    def _validate_reconstructed_template(
        self,
        messages: list[dict[str, Any]],
        prompt_ids: list[int],
        response_ids: list[int],
        response_mask: list[int],
        token_cache: "_ProcessorPrefixTokenCache | None" = None,
    ) -> None:
        full_ids = self._tokenize(messages, add_generation_prompt=False, token_cache=token_cache)
        reconstructed_ids = prompt_ids + response_ids
        if reconstructed_ids != full_ids:
            raise ValueError(
                "tau* adapter reconstructed token ids do not match the model chat template: "
                f"full={len(full_ids)} reconstructed={len(reconstructed_ids)}."
            )
        if len(response_ids) != len(response_mask):
            raise ValueError(
                f"tau* adapter produced misaligned response_ids and response_mask: "
                f"{len(response_ids)} != {len(response_mask)}"
            )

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
