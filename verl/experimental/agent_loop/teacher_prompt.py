from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from verl.experimental.agent_loop.teacher_fewshot import load_teacher_fewshot_transcript
from verl.protocol import DataProto


_TEACHER_LOGPROB_REQUEST_META_KEY = "teacher_logprob_request_contract"


class TeacherPromptBuildResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    messages: list[dict[str, Any]]
    logical_prompt_ids: list[int]
    server_prompt_ids: list[int]
    multimodal_surplus: int = 0
    images: list[Image.Image] | None = None
    videos: list[Any] | None = None

    @field_validator("logical_prompt_ids", "server_prompt_ids", mode="before")
    @classmethod
    def _normalize_prompt_ids(cls, value: Any) -> list[int]:
        return [int(token_id) for token_id in list(value)]

    @field_validator("multimodal_surplus")
    @classmethod
    def _validate_surplus(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"multimodal_surplus must be non-negative, got {value}.")
        return int(value)

    @model_validator(mode="after")
    def _validate_lengths(self) -> "TeacherPromptBuildResult":
        if not self.messages:
            raise ValueError("TeacherPromptBuildResult.messages must be non-empty.")
        expected_surplus = len(self.logical_prompt_ids) - len(self.server_prompt_ids)
        if expected_surplus != self.multimodal_surplus:
            raise ValueError(
                "TeacherPromptBuildResult multimodal_surplus must equal logical/server prompt length delta, "
                f"got surplus={self.multimodal_surplus}, expected={expected_surplus}."
            )
        return self


class TeacherLogprobRequestContract(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    sequence_ids: list[int]
    routing_key: Any = None
    logprob_start_len: int
    expected_logprob_rows: int
    expected_mm_prefix_surplus: int = 0
    multi_modal_data: dict[str, Any] | None = None
    logical_prompt_length: int | None = None
    server_prompt_length: int | None = None
    response_length: int | None = None

    @field_validator("sequence_ids", mode="before")
    @classmethod
    def _normalize_sequence_ids(cls, value: Any) -> list[int]:
        return [int(token_id) for token_id in list(value)]

    @classmethod
    def from_prompt_views(
        cls,
        *,
        server_prompt_ids: list[int],
        logical_prompt_length: int,
        response_ids: list[int],
        routing_key: Any = None,
        multi_modal_data: dict[str, Any] | None = None,
    ) -> "TeacherLogprobRequestContract":
        normalized_server_prompt_ids = [int(token_id) for token_id in list(server_prompt_ids)]
        normalized_response_ids = [int(token_id) for token_id in list(response_ids)]
        server_prompt_length = len(normalized_server_prompt_ids)
        response_length = len(normalized_response_ids)
        if logical_prompt_length < server_prompt_length:
            raise ValueError(
                "TeacherLogprobRequestContract.from_prompt_views requires logical_prompt_length >= server prompt "
                f"length, got logical_prompt_length={logical_prompt_length}, server_prompt_length={server_prompt_length}."
            )
        expected_mm_prefix_surplus = logical_prompt_length - server_prompt_length
        return cls(
            sequence_ids=normalized_server_prompt_ids + normalized_response_ids,
            routing_key=routing_key,
            logprob_start_len=server_prompt_length - 1 + expected_mm_prefix_surplus,
            expected_logprob_rows=response_length,
            expected_mm_prefix_surplus=expected_mm_prefix_surplus,
            multi_modal_data=multi_modal_data,
            logical_prompt_length=logical_prompt_length,
            server_prompt_length=server_prompt_length,
            response_length=response_length,
        )

    @model_validator(mode="after")
    def _validate_request(self) -> "TeacherLogprobRequestContract":
        if not self.sequence_ids:
            raise ValueError("TeacherLogprobRequestContract.sequence_ids must be non-empty.")
        if self.logprob_start_len < 0:
            raise ValueError(
                f"TeacherLogprobRequestContract.logprob_start_len must be non-negative, got {self.logprob_start_len}."
            )
        if self.expected_logprob_rows < 0:
            raise ValueError(
                "TeacherLogprobRequestContract.expected_logprob_rows must be non-negative, "
                f"got {self.expected_logprob_rows}."
            )
        if self.expected_mm_prefix_surplus < 0:
            raise ValueError(
                "TeacherLogprobRequestContract.expected_mm_prefix_surplus must be non-negative, "
                f"got {self.expected_mm_prefix_surplus}."
            )
        TeacherLogprobRequestMetadata(
            logprob_start_len=self.logprob_start_len,
            expected_logprob_rows=self.expected_logprob_rows,
            expected_mm_prefix_surplus=self.expected_mm_prefix_surplus,
            logical_prompt_length=self.logical_prompt_length,
            server_prompt_length=self.server_prompt_length,
            response_length=self.response_length,
            sequence_length=len(self.sequence_ids),
        )
        return self

    def to_manager_kwargs(self) -> dict[str, Any]:
        return {
            "sequence_ids": list(self.sequence_ids),
            "multi_modal_data": self.multi_modal_data,
            "routing_key": self.routing_key,
            "logprob_start_len": self.logprob_start_len,
            "expected_mm_prefix_surplus": self.expected_mm_prefix_surplus,
            "expected_logprob_rows": self.expected_logprob_rows,
            "request_contract_proto": self.to_dataproto(),
        }

    def to_dataproto(self) -> DataProto:
        return TeacherLogprobRequestMetadata(
            logprob_start_len=self.logprob_start_len,
            expected_logprob_rows=self.expected_logprob_rows,
            expected_mm_prefix_surplus=self.expected_mm_prefix_surplus,
            logical_prompt_length=self.logical_prompt_length,
            server_prompt_length=self.server_prompt_length,
            response_length=self.response_length,
            sequence_length=len(self.sequence_ids),
        ).to_dataproto()


class TeacherLogprobRequestMetadata(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    logprob_start_len: int
    expected_logprob_rows: int
    expected_mm_prefix_surplus: int = 0
    logical_prompt_length: int | None = None
    server_prompt_length: int | None = None
    response_length: int | None = None
    sequence_length: int | None = None

    @model_validator(mode="after")
    def _validate_metadata(self) -> "TeacherLogprobRequestMetadata":
        if self.logprob_start_len < 0:
            raise ValueError(f"TeacherLogprobRequestMetadata.logprob_start_len must be non-negative, got {self.logprob_start_len}.")
        if self.expected_logprob_rows < 0:
            raise ValueError(
                "TeacherLogprobRequestMetadata.expected_logprob_rows must be non-negative, "
                f"got {self.expected_logprob_rows}."
            )
        if self.expected_mm_prefix_surplus < 0:
            raise ValueError(
                "TeacherLogprobRequestMetadata.expected_mm_prefix_surplus must be non-negative, "
                f"got {self.expected_mm_prefix_surplus}."
            )
        detailed_lengths = (
            self.logical_prompt_length,
            self.server_prompt_length,
            self.response_length,
            self.sequence_length,
        )
        if any(length is not None for length in detailed_lengths):
            if not all(length is not None for length in detailed_lengths):
                raise ValueError(
                    "TeacherLogprobRequestMetadata detailed lengths must be provided together: "
                    f"logical_prompt_length={self.logical_prompt_length}, "
                    f"server_prompt_length={self.server_prompt_length}, "
                    f"response_length={self.response_length}, "
                    f"sequence_length={self.sequence_length}."
                )
            assert self.logical_prompt_length is not None
            assert self.server_prompt_length is not None
            assert self.response_length is not None
            assert self.sequence_length is not None
            if self.logical_prompt_length <= 0 or self.server_prompt_length <= 0:
                raise ValueError(
                    "TeacherLogprobRequestMetadata prompt lengths must be positive, "
                    f"got logical={self.logical_prompt_length}, server={self.server_prompt_length}."
                )
            if self.response_length < 0 or self.sequence_length <= 0:
                raise ValueError(
                    "TeacherLogprobRequestMetadata response/sequence lengths must be valid, "
                    f"got response_length={self.response_length}, sequence_length={self.sequence_length}."
                )
            if self.logical_prompt_length < self.server_prompt_length:
                raise ValueError(
                    "TeacherLogprobRequestMetadata logical prompt length must be >= server prompt length, "
                    f"got logical={self.logical_prompt_length}, server={self.server_prompt_length}."
                )
            if self.expected_logprob_rows != self.response_length:
                raise ValueError(
                    "TeacherLogprobRequestMetadata expected_logprob_rows must equal response_length, "
                    f"got expected_logprob_rows={self.expected_logprob_rows}, response_length={self.response_length}."
                )
            expected_surplus = self.logical_prompt_length - self.server_prompt_length
            if self.expected_mm_prefix_surplus != expected_surplus:
                raise ValueError(
                    "TeacherLogprobRequestMetadata multimodal surplus must match logical/server prompt delta, "
                    f"got surplus={self.expected_mm_prefix_surplus}, expected={expected_surplus}."
                )
            expected_sequence_len = self.server_prompt_length + self.response_length
            if self.sequence_length != expected_sequence_len:
                raise ValueError(
                    "TeacherLogprobRequestMetadata sequence length must equal "
                    "server_prompt_length + response_length, "
                    f"got sequence_length={self.sequence_length}, expected={expected_sequence_len}."
                )
            expected_start_len = self.server_prompt_length - 1 + self.expected_mm_prefix_surplus
            if self.logprob_start_len != expected_start_len:
                raise ValueError(
                    "TeacherLogprobRequestMetadata start len must equal "
                    "server_prompt_length - 1 + expected_mm_prefix_surplus, "
                    f"got start={self.logprob_start_len}, expected={expected_start_len}."
                )
            compact_start_len = self.server_prompt_length - 1
        else:
            compact_start_len = self.logprob_start_len
        expected_rows = self.sequence_length - compact_start_len - 1 if self.sequence_length is not None else None
        if expected_rows is not None and expected_rows != self.expected_logprob_rows:
            raise ValueError(
                "TeacherLogprobRequestMetadata has inconsistent sequence/logprob lengths: "
                f"seq_len={self.sequence_length} start={self.logprob_start_len} "
                f"surplus={self.expected_mm_prefix_surplus} compact_start={compact_start_len} "
                f"expected_rows={self.expected_logprob_rows} computed_rows={expected_rows}."
            )
        return self

    def to_dataproto(self) -> DataProto:
        return DataProto.from_dict(meta_info={_TEACHER_LOGPROB_REQUEST_META_KEY: self.model_dump(mode="python")})

    @classmethod
    def from_dataproto(cls, proto: DataProto) -> "TeacherLogprobRequestMetadata":
        payload = proto.meta_info.get(_TEACHER_LOGPROB_REQUEST_META_KEY)
        if not isinstance(payload, dict):
            raise ValueError(
                "TeacherLogprobRequestMetadata DataProto payload is missing or invalid: "
                f"meta_info_keys={sorted(proto.meta_info)}."
            )
        return cls.model_validate(payload)


class TeacherLogprobRows(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    ids: torch.Tensor
    logprobs: torch.Tensor

    @model_validator(mode="after")
    def _validate_shapes(self) -> "TeacherLogprobRows":
        if self.ids.dim() != 2 or self.logprobs.dim() != 2:
            raise ValueError(
                "TeacherLogprobRows requires rank-2 tensors, "
                f"got ids_dim={self.ids.dim()} logprobs_dim={self.logprobs.dim()}."
            )
        if self.ids.shape != self.logprobs.shape:
            raise ValueError(
                "TeacherLogprobRows ids/logprobs shapes must match, "
                f"got ids={tuple(self.ids.shape)} logprobs={tuple(self.logprobs.shape)}."
            )
        return self

    def to_full_sequence_layout(self, *, prompt_length: int, response_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt_length <= 0:
            raise ValueError("Teacher row adaptation requires a non-empty student prompt.")
        if response_length == 0:
            return self.ids, self.logprobs
        if self.ids.shape[0] != response_length:
            raise ValueError(
                "Teacher response rows must exactly match response length before full-sequence adaptation, "
                f"teacher_rows={self.ids.shape[0]} response_len={response_length}."
            )

        topk = self.ids.shape[1]
        zero_ids = torch.zeros((prompt_length, topk), dtype=self.ids.dtype)
        zero_logprobs = torch.zeros((prompt_length, topk), dtype=self.logprobs.dtype)
        full_ids = torch.cat((zero_ids[:-1], self.ids, zero_ids[-1:].clone()), dim=0)
        full_logprobs = torch.cat((zero_logprobs[:-1], self.logprobs, zero_logprobs[-1:].clone()), dim=0)
        expected_len = prompt_length + response_length
        if full_ids.shape[0] != expected_len or full_logprobs.shape[0] != expected_len:
            raise ValueError(
                "Teacher full-sequence adaptation produced an unexpected row count, "
                f"ids={full_ids.shape[0]}, logprobs={full_logprobs.shape[0]}, expected={expected_len}."
            )
        return full_ids, full_logprobs


def load_teacher_system_prompt(path: str | None) -> str | None:
    if not path:
        return None
    prompt_path = Path(path).expanduser()
    teacher_text = prompt_path.read_text(encoding="utf-8").strip()
    if not teacher_text:
        raise ValueError(f"Teacher system prompt file is empty: {prompt_path}")
    return teacher_text


def load_teacher_fewshot(path: str | None) -> tuple[list[dict[str, Any]], list[Image.Image] | None]:
    if not path:
        return [], None
    messages, images = load_teacher_fewshot_transcript(path)
    if not messages:
        raise ValueError(f"Teacher fewshot transcript produced no messages: {Path(path).expanduser()}")
    return messages, images


def teacher_images_with_runtime(
    teacher_fewshot_images: list[Image.Image] | None,
    runtime_images: list[Image.Image] | None,
) -> list[Image.Image] | None:
    if not teacher_fewshot_images:
        return runtime_images
    merged = list(teacher_fewshot_images)
    if runtime_images:
        merged.extend(runtime_images)
    return merged


def build_teacher_messages(
    messages: list[dict[str, Any]],
    *,
    teacher_system_prompt: str | None,
    teacher_fewshot_messages: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge teacher-only guidance into runtime messages without changing user content."""
    teacher_messages = deepcopy(messages)
    if teacher_system_prompt:
        if teacher_messages and teacher_messages[0].get("role") == "system":
            content = teacher_messages[0].get("content")
            if isinstance(content, str):
                merged = content.rstrip()
                if merged:
                    merged = f"{merged}\n\n{teacher_system_prompt}"
                else:
                    merged = teacher_system_prompt
                teacher_messages[0]["content"] = merged
            elif isinstance(content, list):
                merged_content = deepcopy(content)
                if (
                    merged_content
                    and isinstance(merged_content[-1], dict)
                    and merged_content[-1].get("type") == "text"
                ):
                    existing_text = str(merged_content[-1].get("text", "")).rstrip()
                    merged_content[-1] = {
                        **merged_content[-1],
                        "text": (
                            f"{existing_text}\n\n{teacher_system_prompt}" if existing_text else teacher_system_prompt
                        ),
                    }
                else:
                    merged_content.append({"type": "text", "text": teacher_system_prompt})
                teacher_messages[0]["content"] = merged_content
        else:
            block_mode = any(isinstance(message.get("content"), list) for message in teacher_messages)
            if block_mode:
                system_content: str | list[dict[str, Any]] = [{"type": "text", "text": teacher_system_prompt}]
            else:
                system_content = teacher_system_prompt
            teacher_messages.insert(0, {"role": "system", "content": system_content})

    fewshot_messages = teacher_fewshot_messages or []
    if fewshot_messages:
        insert_at = 1 if teacher_messages and teacher_messages[0].get("role") == "system" else 0
        teacher_messages[insert_at:insert_at] = deepcopy(fewshot_messages)
    return teacher_messages
