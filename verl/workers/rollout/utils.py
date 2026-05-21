# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import logging
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, field_validator

logger = logging.getLogger(__file__)


class SGLangPromptTokenContract(BaseModel):
    """Process-local contract for SGLang token-in multimodal requests.

    `logical_prompt_ids` preserve the expanded prompt ids produced by the local
    HF processor and remain the source of truth for training-side accounting.
    `request_prompt_ids` are the compact ids sent to SGLang when the server is
    expected to rebuild multimodal token spans from `image_data` / `video_data`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    logical_prompt_ids: list[int]
    request_prompt_ids: list[int]
    multimodal_surplus: int = 0

    @field_validator("logical_prompt_ids", "request_prompt_ids", mode="before")
    @classmethod
    def _normalize_prompt_ids(cls, value: Any) -> list[int]:
        return [int(token_id) for token_id in list(value)]

    @field_validator("multimodal_surplus")
    @classmethod
    def _validate_surplus(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"multimodal_surplus must be non-negative, got {value}.")
        return int(value)


def build_sglang_prompt_token_contract(
    prompt_ids: list[int],
    processor,
    *,
    has_image_data: bool,
    has_video_data: bool,
) -> SGLangPromptTokenContract:
    """Prepare prompt ids for SGLang token-in multimodal requests.

    Local HF processors expand Qwen-VL image/video placeholders into repeated
    `<|image_pad|>` / `<|video_pad|>` spans. SGLang expects the compact prompt
    ids plus separate multimodal payloads and performs the expansion itself.
    """

    logical_prompt_ids = [int(token_id) for token_id in list(prompt_ids)]
    request_prompt_ids = logical_prompt_ids

    if has_image_data or has_video_data:
        request_prompt_ids = qwen2_5_vl_dedup_image_tokens(logical_prompt_ids, processor)

    multimodal_surplus = len(logical_prompt_ids) - len(request_prompt_ids)
    return SGLangPromptTokenContract(
        logical_prompt_ids=logical_prompt_ids,
        request_prompt_ids=request_prompt_ids,
        multimodal_surplus=multimodal_surplus,
    )


def get_max_position_embeddings(hf_config) -> int:
    max_len = getattr(hf_config, "max_position_embeddings", None)
    if max_len is None:
        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            max_len = getattr(text_config, "max_position_embeddings", None)

    if max_len is None:
        raise ValueError("max_position_embeddings not found in HFModelConfig!")
    return int(max_len)


class _UvicornServerAutoPort(uvicorn.Server):
    """Uvicorn Server that reports the system-assigned port when port=0."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.actual_port: int | None = None
        self._startup_done: asyncio.Event = asyncio.Event()

    async def startup(self, sockets=None) -> None:
        try:
            await super().startup(sockets=sockets)
            if self.servers and self.config.port == 0:
                sock = self.servers[0].sockets[0]
                self.actual_port = sock.getsockname()[1]
            else:
                self.actual_port = self.config.port
        finally:
            self._startup_done.set()

    async def get_port(self) -> int | None:
        await self._startup_done.wait()
        return self.actual_port


async def run_uvicorn(app: FastAPI, server_args, server_address) -> tuple[int, asyncio.Task]:
    app.server_args = server_args
    config = uvicorn.Config(app, host=server_address, port=0, log_level="warning")
    server = _UvicornServerAutoPort(config)
    server_task = asyncio.create_task(server.serve())
    server_port = await server.get_port()
    if server_port is None:
        # server.startup() failed. await the task to re-raise exception from server.serve()
        await server_task

        # Fails on unexpected situation.
        raise RuntimeError("Unexpected: HTTP server started without reporting listened port")
    logger.info(f"HTTP server started on port {server_port}")
    return server_port, server_task


async def ensure_async_iterator(iterable):
    """Convert an iterable to an async iterator."""
    if hasattr(iterable, "__aiter__"):
        async for item in iterable:
            yield item
    else:
        for item in iterable:
            yield item


def qwen2_5_vl_dedup_image_tokens(prompt_ids: list[int], processor):
    """Deduplicate consecutive image tokens in prompt_ids for Qwen2.5-VL, since vLLM will replicate the
    <|image_pad|> and <|video_pad|> token by image_data.
    For example,
    ```
    <|vision_start|><|image_pad|><|image_pad|>...<|image_pad|><|vision_end|>
    =>
    <|vision_start|><|image_pad|><|vision_end|>
    ```
    """
    processor_image_impl = getattr(processor, "image_processor", processor)
    processor_name = processor_image_impl.__class__.__name__ if processor_image_impl is not None else ""
    image_token_id = getattr(processor, "image_token_id", None)
    video_token_id = getattr(processor, "video_token_id", None)
    if image_token_id is None and processor_image_impl is not processor:
        image_token_id = getattr(processor_image_impl, "image_token_id", None)
    if video_token_id is None and processor_image_impl is not processor:
        video_token_id = getattr(processor_image_impl, "video_token_id", None)
    if image_token_id is None:
        image_token_id = getattr(processor, "IM_TOKEN_ID", None)
    if video_token_id is None:
        video_token_id = getattr(processor, "VIDEO_TOKEN_ID", None)

    if processor is not None and (
        "Qwen2VLImageProcessor" in processor_name or "QwenVLImageProcessor" in processor_name
    ):
        prompt_ids = np.array(prompt_ids)
        mask = np.ones(len(prompt_ids), dtype=bool)
        is_value = prompt_ids == image_token_id
        if video_token_id is not None:
            is_value |= prompt_ids == video_token_id
        mask[1:] &= ~(is_value[1:] & is_value[:-1])
        return prompt_ids[mask].tolist()
    else:
        return prompt_ids
