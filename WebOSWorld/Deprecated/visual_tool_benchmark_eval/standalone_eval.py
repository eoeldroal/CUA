from __future__ import annotations

import argparse
import asyncio
import base64
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import json
from math import ceil, floor
import re
import sys
from time import perf_counter
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import numpy as np
from jinja2 import BaseLoader, Environment
from omegaconf import OmegaConf
from PIL import Image

from WebOSWorld.Deprecated.visual_tool_benchmark_eval.benchmark_data import BenchmarkSample, compute_score, iter_samples
from verl.tools.schemas import OpenAIFunctionToolSchema


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone visual tool benchmark evaluator using SGLang.")
    parser.add_argument("--server-base-url", required=True, help="SGLang OpenAI-compatible base URL, e.g. http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default=None, help="Model name served by SGLang. If omitted, fetch via /models.")
    parser.add_argument("--data-root", default="/NHNHOME/OSWorld/data/benchmarks")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["vstar", "hrbench_4k", "hrbench_8k", "chartqapro"],
        help="Benchmarks to evaluate together.",
    )
    parser.add_argument("--tool-config", default="/NHNHOME/OSWorld/recipe/deepeyes/configs/image_zoom_in_tool_config.yaml")
    parser.add_argument("--max-samples-per-benchmark", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--response-length-budget", type=int, default=16384)
    parser.add_argument("--max-tool-response-length", type=int, default=256)
    parser.add_argument("--tool-response-truncate-side", choices=["left", "middle", "right"], default="middle")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--rollout-dump-dir", default=None)
    return parser.parse_args()


@dataclass
class ToolResponse:
    text: str | None = None
    image: list[Any] | None = None
    video: list[Any] | None = None

    def __post_init__(self) -> None:
        if self.image is not None and not isinstance(self.image, list):
            raise ValueError(f"Image must be a list, but got {type(self.image)}.")
        if self.video is not None and not isinstance(self.video, list):
            raise ValueError(f"Video must be a list, but got {type(self.video)}.")


class NativeImageZoomInTool:
    MIN_DIMENSION = 28

    def __init__(self, config: dict[str, Any], tool_schema: Any):
        self.config = config
        self.tool_schema = tool_schema
        if isinstance(tool_schema, OpenAIFunctionToolSchema):
            self.name = str(tool_schema.function.name)
        else:
            self.name = str(tool_schema["function"]["name"])
        self._instance_dict: dict[str, dict[str, Any]] = {}

    def _validate_bbox(self, left: float, top: float, right: float, bottom: float) -> bool:
        if not (left < right and top < bottom):
            return False
        height = bottom - top
        width = right - left
        if min(height, width) == 0:
            return False
        return max(height, width) / min(height, width) <= 100

    def _maybe_resize_bbox(self, bbox_2d: list[float], image_width: int, image_height: int) -> list[float] | None:
        left, top, right, bottom = bbox_2d
        left = max(0.0, float(left))
        top = max(0.0, float(top))
        right = min(float(image_width), float(right))
        bottom = min(float(image_height), float(bottom))

        if not self._validate_bbox(left, top, right, bottom):
            return None

        current_bbox = [left, top, right, bottom]
        height = bottom - top
        width = right - left

        if height < self.MIN_DIMENSION or width < self.MIN_DIMENSION:
            center_x = (left + right) / 2.0
            center_y = (top + bottom) / 2.0
            min_dim = min(height, width)
            if min_dim == 0:
                return None

            ratio = self.MIN_DIMENSION / min_dim
            target_width = width * ratio
            target_height = height * ratio

            if target_width > image_width:
                scale_down = image_width / target_width
                target_width = image_width
                target_height *= scale_down

            if target_height > image_height:
                scale_down = image_height / target_height
                target_height = image_height
                target_width *= scale_down

            new_left = center_x - target_width / 2.0
            new_top = center_y - target_height / 2.0

            if new_left < 0:
                new_left = 0
            if new_top < 0:
                new_top = 0
            if new_left + target_width > image_width:
                new_left = image_width - target_width
            if new_top + target_height > image_height:
                new_top = image_height - target_height

            current_bbox = [
                floor(new_left),
                floor(new_top),
                ceil(new_left + target_width),
                ceil(new_top + target_height),
            ]

        final_left, final_top, final_right, final_bottom = current_bbox
        if not self._validate_bbox(final_left, final_top, final_right, final_bottom):
            return None

        final_height = floor(final_bottom) - floor(final_top)
        final_width = floor(final_right) - floor(final_left)
        if final_height < self.MIN_DIMENSION or final_width < self.MIN_DIMENSION:
            return None
        return current_bbox

    async def create(self, instance_id: str | None = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        create_kwargs = kwargs.get("create_kwargs", {})
        if create_kwargs:
            kwargs.update(create_kwargs)
        image = kwargs.get("image")
        if image is None:
            raise ValueError("Missing required 'image' parameter in kwargs")
        if not isinstance(image, Image.Image):
            raise TypeError(f"Native evaluator expects a PIL image, got {type(image).__name__}")
        self._instance_dict[instance_id] = {"image": image, "response": "", "reward": 0.0}
        return instance_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        bbox_2d = parameters.get("bbox_2d")
        label = parameters.get("label", "")

        if not bbox_2d or len(bbox_2d) != 4:
            return (
                ToolResponse(text="Error: bbox_2d parameter is missing or not a list of 4 numbers."),
                -0.05,
                {"success": False},
            )

        image = self._instance_dict[instance_id]["image"]
        image_width, image_height = image.size

        try:
            resized_bbox = self._maybe_resize_bbox(bbox_2d, image_width=image_width, image_height=image_height)
            if resized_bbox is None:
                error_msg = (
                    f"Error: The specified bounding box {bbox_2d} is invalid or results in a crop smaller than "
                    f"the minimum size of {self.MIN_DIMENSION}x{self.MIN_DIMENSION}."
                )
                return ToolResponse(text=error_msg), -0.05, {"success": False}
            cropped_image = image.crop(resized_bbox)
        except Exception as exc:
            return ToolResponse(text=f"Error processing image zoom-in: {exc}"), -0.05, {"success": False}

        response_text = f"Zoomed in on the image to the region {bbox_2d}."
        if label:
            response_text = f"Zoomed in on the image to the region {bbox_2d} with label {label}."

        return ToolResponse(image=[cropped_image], text=response_text), 0.0, {"success": True}

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)


class ToolRuntime:
    def __init__(self, tool_config_path: str):
        tool_cfg = OmegaConf.load(tool_config_path)
        if len(tool_cfg.tools) != 1:
            raise ValueError("This standalone evaluator currently expects exactly one tool in the config.")
        entry = tool_cfg.tools[0]
        class_name = str(entry["class_name"])
        if class_name != "verl.tools.image_zoom_in_tool.ImageZoomInTool":
            raise ValueError(f"Unsupported standalone tool class: {class_name}")
        schema = OmegaConf.to_container(entry["tool_schema"], resolve=True)
        config = OmegaConf.to_container(entry.get("config", {}), resolve=True)
        if not isinstance(schema, dict) or not isinstance(config, dict):
            raise TypeError("Tool schema and config must be dictionaries.")
        self.tool_cls = NativeImageZoomInTool
        self.schema = OpenAIFunctionToolSchema.model_validate(schema)
        self.config = config

    def openai_schema(self) -> dict[str, Any]:
        return self.schema.model_dump(exclude_unset=True, exclude_none=True)

    async def create_session(
        self,
        image_bytes: bytes,
        *,
        max_tool_response_length: int,
        tool_response_truncate_side: str,
    ):
        tool = self.tool_cls(self.config, self.schema)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        return ToolSession(
            tool=tool,
            image=image,
            max_tool_response_length=max_tool_response_length,
            tool_response_truncate_side=tool_response_truncate_side,
        )


class ToolSession:
    def __init__(self, *, tool, image: Image.Image, max_tool_response_length: int, tool_response_truncate_side: str):
        self.tool = tool
        self.image = image
        self.max_tool_response_length = max_tool_response_length
        self.tool_response_truncate_side = tool_response_truncate_side

    async def execute(self, name: str, arguments_json: str) -> tuple[dict[str, Any], str, dict[str, Any]]:
        if name != self.tool.name:
            message = f"Unknown function '{name}'. Available tools: ['{self.tool.name}']"
            response = ToolResponse(text=message)
            return _tool_response_to_message(response), _tool_response_to_transcript(response), {
                "success": False,
                "tool_error": "unknown_tool",
                "tool_error_message": message,
            }
        try:
            parameters = json.loads(arguments_json)
        except json.JSONDecodeError as exc:
            message = f"Invalid JSON in arguments for '{name}': {exc}"
            response = ToolResponse(text=message)
            return _tool_response_to_message(response), _tool_response_to_transcript(response), {
                "success": False,
                "tool_error": "invalid_json",
                "tool_error_message": message,
            }
        instance_id = None
        try:
            postprocess_tool_arguments = getattr(self.tool, "postprocess_tool_arguments", None)
            if callable(postprocess_tool_arguments):
                parameters = postprocess_tool_arguments(parameters)
            instance_id, _ = await self.tool.create(create_kwargs={"image": self.image})
            response, _, result = await self.tool.execute(instance_id, parameters)
        except Exception as exc:
            message = f"Error executing tool '{name}': {exc}"
            response = ToolResponse(text=message)
            return _tool_response_to_message(response), _tool_response_to_transcript(response), {
                "success": False,
                "tool_error": "execution_error",
                "tool_error_message": message,
            }
        finally:
            if instance_id:
                await self.tool.release(instance_id)
        if not isinstance(response, ToolResponse):
            raise TypeError(f"Tool returned unexpected response type: {type(response).__name__}")
        response = _truncate_tool_response(
            response,
            max_tool_response_length=self.max_tool_response_length,
            truncate_side=self.tool_response_truncate_side,
        )
        tool_message = _tool_response_to_message(response)
        transcript = _tool_response_to_transcript(response)
        return tool_message, transcript, dict(result or {})

    async def close(self) -> None:
        return None


class TrainingPromptRenderer:
    def __init__(self, *, deepeyes_config_path: str):
        cfg = OmegaConf.load(deepeyes_config_path)
        template_text = cfg.actor_rollout_ref.model.custom_chat_template
        self._env = Environment(loader=BaseLoader(), autoescape=False)
        self._template = self._env.from_string(template_text)

    def render_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> str:
        return self._template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            add_vision_id=False,
        )

    def render_tool_response_fragment(self, tool_message: dict[str, Any]) -> str:
        rendered = self.render_messages([tool_message], tools=None, add_generation_prompt=True)
        system_prefix = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        if rendered.startswith(system_prefix):
            return rendered[len(system_prefix) :]
        return rendered


def _tool_response_to_message(response: ToolResponse) -> dict[str, Any]:
    if response.image:
        content: list[dict[str, Any]] = []
        for image in response.image:
            content.append({"type": "image_url", "image_url": {"url": _pil_to_data_uri(image)}})
        if response.text:
            content.append({"type": "text", "text": response.text})
        return {"role": "tool", "content": content}
    if response.text is not None:
        return {"role": "tool", "content": response.text}
    return {"role": "tool", "content": ""}


def _truncate_tool_response(
    response: ToolResponse,
    *,
    max_tool_response_length: int,
    truncate_side: str,
) -> ToolResponse:
    tool_response_text = response.text
    if tool_response_text and len(tool_response_text) > max_tool_response_length:
        if max_tool_response_length <= 0:
            tool_response_text = ""
        elif truncate_side == "left":
            tool_response_text = tool_response_text[:max_tool_response_length] + "...(truncated)"
        elif truncate_side == "right":
            tool_response_text = "(truncated)..." + tool_response_text[-max_tool_response_length:]
        else:
            length = max_tool_response_length // 2
            tool_response_text = (
                tool_response_text[:length] + "...(truncated)..." + tool_response_text[-length:]
            )

    payload: dict[str, Any] = {}
    if tool_response_text is not None:
        payload["text"] = tool_response_text
    if response.image is not None:
        payload["image"] = response.image
    if response.video is not None:
        payload["video"] = response.video
    return ToolResponse(**payload)


def _tool_response_to_transcript(response: ToolResponse) -> str:
    parts: list[str] = []
    if response.image:
        parts.append("[tool_image]")
    if response.text:
        parts.append(response.text)
    text = "\n".join(parts).strip()
    return f"<tool_response>\n{text}\n</tool_response>"


def _pil_to_data_uri(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def _assistant_message_to_dict(message: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": _assistant_message_to_raw_text(message)}


def _assistant_message_to_transcript(message: Any) -> str:
    return _assistant_message_to_raw_text(message)


def _assistant_message_to_raw_text(message: Any) -> str:
    pieces: list[str] = []
    if message.content:
        pieces.append(message.content)
    for tool_call in message.tool_calls or []:
        try:
            arguments = json.loads(tool_call.function.arguments)
        except Exception:
            arguments = tool_call.function.arguments
        payload = {"name": tool_call.function.name, "arguments": arguments}
        pieces.append("<tool_call>\n" + json.dumps(payload, ensure_ascii=False) + "\n</tool_call>")
    return "\n".join(piece for piece in pieces if piece).strip()


def _extract_training_tool_calls(message: Any) -> list[dict[str, str]]:
    if message.tool_calls:
        results: list[dict[str, str]] = []
        for tool_call in message.tool_calls:
            results.append(
                {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                    "id": tool_call.id,
                }
            )
        return results

    text = _assistant_message_to_raw_text(message)
    if not text or "<tool_call>" not in text or "</tool_call>" not in text:
        return []

    matches = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    results = []
    for idx, match in enumerate(matches):
        try:
            parsed = json.loads(match)
            results.append(
                {
                    "name": parsed["name"],
                    "arguments": json.dumps(parsed["arguments"], ensure_ascii=False),
                    "id": f"local_call_{idx}",
                }
            )
        except Exception:
            continue
    return results


async def _resolve_model_name(client: AsyncOpenAI, requested: str | None) -> str:
    if requested:
        return requested
    models = await client.models.list()
    if not models.data:
        raise RuntimeError("SGLang server returned no models from /models.")
    return models.data[0].id


class TokenCounter:
    def __init__(self, *, server_base_url: str, model_name: str, deepeyes_config_path: str):
        import httpx
        from jinja2 import BaseLoader, Environment

        self._httpx = httpx
        self.model_name = model_name
        self.tokenize_url = self._build_tokenize_url(server_base_url)
        cfg = OmegaConf.load(deepeyes_config_path)
        template_text = cfg.actor_rollout_ref.model.custom_chat_template
        self._env = Environment(loader=BaseLoader(), autoescape=False)
        self._template = self._env.from_string(template_text)

    @staticmethod
    def _build_tokenize_url(server_base_url: str) -> str:
        parts = urlsplit(server_base_url.rstrip("/"))
        path = parts.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3] + "/v1/tokenize"
        else:
            path = path + "/v1/tokenize"
        return urlunsplit((parts.scheme, parts.netloc, path, "", ""))

    async def tokenize_count(self, text: str) -> int:
        async with self._httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.tokenize_url, json={"model": self.model_name, "prompt": text})
            response.raise_for_status()
            payload = response.json()
        count = payload.get("count")
        if not isinstance(count, int):
            raise ValueError(f"Unexpected tokenize response: {payload}")
        return count

    async def count_tool_message_tokens(self, tool_message: dict[str, Any]) -> int:
        rendered = self._template.render(
            messages=[tool_message],
            tools=None,
            add_generation_prompt=False,
            add_vision_id=False,
        )
        return await self.tokenize_count(rendered)


def _extract_completion_tokens(response: Any) -> int | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    completion_tokens = getattr(usage, "completion_tokens", None)
    if isinstance(completion_tokens, int):
        return completion_tokens
    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
        return int(usage["completion_tokens"])
    return None


def _collect_image_data(messages: list[dict[str, Any]]) -> list[str]:
    images: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "image_url":
                    image_url = item.get("image_url")
                    if isinstance(image_url, dict):
                        url = image_url.get("url")
                        if isinstance(url, str):
                            images.append(url)
                elif item.get("type") == "image" and isinstance(item.get("image"), str):
                    images.append(item["image"])
    return images


async def run_sample(
    *,
    client: AsyncOpenAI,
    model_name: str,
    sample: BenchmarkSample,
    tool_runtime: ToolRuntime,
    max_turns: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    response_length_budget: int,
    max_tool_response_length: int,
    tool_response_truncate_side: str,
    generation_idx: int,
    num_generations: int,
    token_counter: TokenCounter,
) -> dict[str, Any]:
    messages = [json.loads(json.dumps(m)) for m in sample.messages]
    prompt_messages = json.loads(json.dumps(messages))
    transcript_parts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    tool_calls_used = 0
    trajectory_response_tokens = 0
    tool_session = await tool_runtime.create_session(
        sample.image_bytes,
        max_tool_response_length=max_tool_response_length,
        tool_response_truncate_side=tool_response_truncate_side,
    )
    try:
        for turn_idx in range(1, max_turns + 1):
            remaining_response_budget = response_length_budget - trajectory_response_tokens
            if remaining_response_budget <= 0:
                break
            request_max_tokens = min(max_tokens, remaining_response_budget)
            response = await client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=[tool_runtime.openai_schema()],
                temperature=temperature,
                top_p=top_p,
                max_tokens=request_max_tokens,
                extra_body={
                    "top_k": top_k,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            )
            assistant = response.choices[0].message
            messages.append(_assistant_message_to_dict(assistant))
            assistant_transcript = _assistant_message_to_transcript(assistant)
            if assistant_transcript:
                transcript_parts.append(assistant_transcript)
            assistant_completion_tokens = _extract_completion_tokens(response)
            if assistant_completion_tokens is None:
                assistant_completion_tokens = await token_counter.tokenize_count(assistant_transcript)
            trajectory_response_tokens += assistant_completion_tokens
            if trajectory_response_tokens >= response_length_budget:
                break

            current_tool_calls = _extract_training_tool_calls(assistant)
            if not current_tool_calls:
                break

            tool_call = current_tool_calls[0]
            tool_calls_used += 1
            tool_events.append(
                {
                    "turn": turn_idx,
                    "tool_name": tool_call["name"],
                    "tool_arguments": tool_call["arguments"],
                }
            )
            tool_message, tool_transcript, tool_result = await tool_session.execute(
                tool_call["name"],
                tool_call["arguments"],
            )
            tool_events[-1]["tool_response"] = _tool_message_to_dump_text(tool_message)
            tool_events[-1]["tool_result"] = tool_result
            tool_response_tokens = await token_counter.count_tool_message_tokens(tool_message)
            if trajectory_response_tokens + tool_response_tokens >= response_length_budget:
                tool_events[-1]["tool_response_budget_overflow"] = True
                break
            tool_message["tool_call_id"] = tool_call["id"]
            messages.append(tool_message)
            transcript_parts.append(tool_transcript)
            trajectory_response_tokens += tool_response_tokens

        transcript = "\n".join(part for part in transcript_parts if part).strip()
        score_dict = compute_score(sample.benchmark, transcript, sample.ground_truth, sample.extra_info)
        return {
            "sample_id": sample.sample_id,
            "benchmark": sample.benchmark,
            "ground_truth": sample.ground_truth,
            "generation_idx": generation_idx,
            "num_generations": num_generations,
            "score": float(score_dict["score"]),
            "metrics": score_dict,
            "num_turns": turn_idx,
            "num_tool_calls": tool_calls_used,
            "transcript": transcript,
            "prompt_messages": prompt_messages,
            "full_messages": messages,
            "tool_events": tool_events,
            "trajectory_response_tokens": trajectory_response_tokens,
        }
    finally:
        await tool_session.close()


async def run_sample_native(
    *,
    client: Any,
    model_name: str,
    sample: BenchmarkSample,
    tool_runtime: ToolRuntime,
    prompt_renderer: TrainingPromptRenderer,
    max_turns: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    response_length_budget: int,
    max_tool_response_length: int,
    tool_response_truncate_side: str,
    generation_idx: int,
    num_generations: int,
    token_counter: TokenCounter,
) -> dict[str, Any]:
    del model_name
    messages = [json.loads(json.dumps(m)) for m in sample.messages]
    prompt_messages = json.loads(json.dumps(messages))
    transcript_parts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    tool_calls_used = 0
    trajectory_response_tokens = 0
    turn_idx = 0
    tool_session = await tool_runtime.create_session(
        sample.image_bytes,
        max_tool_response_length=max_tool_response_length,
        tool_response_truncate_side=tool_response_truncate_side,
    )
    try:
        for turn_idx in range(1, max_turns + 1):
            remaining_response_budget = response_length_budget - trajectory_response_tokens
            if remaining_response_budget <= 0:
                break
            request_max_tokens = min(max_tokens, remaining_response_budget)
            prompt_text = prompt_renderer.render_messages(
                messages,
                tools=[tool_runtime.openai_schema()],
                add_generation_prompt=True,
            )
            response = await client.generate(
                prompt_text=prompt_text,
                image_data=_collect_image_data(messages),
                sampling_params={
                    "max_new_tokens": request_max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "skip_special_tokens": False,
                    "spaces_between_special_tokens": False,
                },
            )
            assistant_text = getattr(response, "text", "")
            assistant_message = SimpleNamespace(content=assistant_text, tool_calls=None)
            messages.append(_assistant_message_to_dict(assistant_message))
            if assistant_text:
                transcript_parts.append(assistant_text)
            output_ids = getattr(response, "output_ids", None)
            assistant_completion_tokens = len(output_ids) if isinstance(output_ids, list) else None
            if assistant_completion_tokens is None:
                assistant_completion_tokens = await token_counter.tokenize_count(assistant_text)
            trajectory_response_tokens += assistant_completion_tokens
            if trajectory_response_tokens >= response_length_budget:
                break

            current_tool_calls = _extract_training_tool_calls(assistant_message)
            if not current_tool_calls:
                break

            tool_call = current_tool_calls[0]
            tool_calls_used += 1
            tool_events.append(
                {
                    "turn": turn_idx,
                    "tool_name": tool_call["name"],
                    "tool_arguments": tool_call["arguments"],
                }
            )
            tool_message, tool_transcript, tool_result = await tool_session.execute(
                tool_call["name"], tool_call["arguments"]
            )
            tool_events[-1]["tool_response"] = _tool_message_to_dump_text(tool_message)
            tool_events[-1]["tool_result"] = tool_result
            tool_fragment = prompt_renderer.render_tool_response_fragment(tool_message)
            tool_response_tokens = await token_counter.tokenize_count(tool_fragment)
            if trajectory_response_tokens + tool_response_tokens >= response_length_budget:
                tool_events[-1]["tool_response_budget_overflow"] = True
                break
            tool_message["tool_call_id"] = tool_call["id"]
            messages.append(tool_message)
            transcript_parts.append(tool_transcript)
            trajectory_response_tokens += tool_response_tokens

        transcript = "\n".join(part for part in transcript_parts if part).strip()
        score_dict = compute_score(sample.benchmark, transcript, sample.ground_truth, sample.extra_info)
        return {
            "sample_id": sample.sample_id,
            "benchmark": sample.benchmark,
            "ground_truth": sample.ground_truth,
            "generation_idx": generation_idx,
            "num_generations": num_generations,
            "score": float(score_dict["score"]),
            "metrics": score_dict,
            "num_turns": turn_idx,
            "num_tool_calls": tool_calls_used,
            "transcript": transcript,
            "prompt_messages": prompt_messages,
            "full_messages": messages,
            "tool_events": tool_events,
            "trajectory_response_tokens": trajectory_response_tokens,
        }
    finally:
        await tool_session.close()


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"overall": {}, "per_benchmark": {}, "validation_metrics": {}}
    if not results:
        return summary

    overall_scores = [float(r["score"]) for r in results]
    overall_tool_calls = [int(r["num_tool_calls"]) for r in results]
    overall_turns = [int(r["num_turns"]) for r in results]
    summary["overall"] = {
        "num_samples": len(results),
        "mean_score": sum(overall_scores) / len(overall_scores),
        "mean_tool_calls": sum(overall_tool_calls) / len(overall_tool_calls),
        "mean_turns": sum(overall_turns) / len(overall_turns),
        "tool_use_rate": sum(1 for v in overall_tool_calls if v > 0) / len(overall_tool_calls),
        "score_error_count": sum(1 for r in results if r.get("metrics", {}).get("score_error")),
        "runtime_error_count": sum(1 for r in results if r.get("metrics", {}).get("runtime_error")),
        "num_generations": results[0].get("num_generations", 1),
    }

    buckets: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        buckets.setdefault(result["benchmark"], []).append(result)
    for benchmark, items in buckets.items():
        scores = [float(item["score"]) for item in items]
        tool_calls = [int(item["num_tool_calls"]) for item in items]
        turns = [int(item["num_turns"]) for item in items]
        summary["per_benchmark"][benchmark] = {
            "num_samples": len(items),
            "mean_score": sum(scores) / len(scores),
            "mean_tool_calls": sum(tool_calls) / len(tool_calls),
            "mean_turns": sum(turns) / len(turns),
            "tool_use_rate": sum(1 for v in tool_calls if v > 0) / len(tool_calls),
            "score_error_count": sum(1 for item in items if item.get("metrics", {}).get("score_error")),
            "runtime_error_count": sum(1 for item in items if item.get("metrics", {}).get("runtime_error")),
            "num_generations": items[0].get("num_generations", 1),
        }

    data_sources = [str(r["benchmark"]) for r in results]
    sample_uids = [str(r["sample_id"]) for r in results]
    infos_dict = {
        "score": [float(r.get("score", 0.0)) for r in results],
        "acc": [float(r.get("metrics", {}).get("acc", r.get("score", 0.0))) for r in results],
        "format_error": [float(r.get("metrics", {}).get("format_error", 0.0)) for r in results],
        "num_tool_calls": [float(r.get("num_tool_calls", 0)) for r in results],
        "num_turns": [float(r.get("num_turns", 0)) for r in results],
        "pred": [r.get("metrics", {}).get("predicted_answer") for r in results],
        "trajectory_response_tokens": [float(r.get("trajectory_response_tokens", 0)) for r in results],
    }
    summary["validation_metrics"]["per_benchmark"] = process_validation_metrics(data_sources, sample_uids, infos_dict)
    summary["validation_metrics"]["overall"] = process_validation_metrics(
        ["overall"] * len(results),
        sample_uids,
        infos_dict,
    ).get("overall", {})
    return summary


def _bootstrap_metric(
    data: list[Any],
    subset_size: int,
    reduce_fns: list[Callable[[np.ndarray], float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    data_np = np.array(data, dtype=object)
    metric_results = np.empty((len(reduce_fns), n_bootstrap), dtype=np.float64)
    bootstrap_idxs = rng.choice(len(data_np), size=(n_bootstrap, subset_size), replace=True)
    for fn_idx, reduce_fn in enumerate(reduce_fns):
        for boot_idx in range(n_bootstrap):
            metric_results[fn_idx, boot_idx] = reduce_fn(data_np[bootstrap_idxs[boot_idx]])
    return [
        (float(np.mean(metric_results[fn_idx])), float(np.std(metric_results[fn_idx])))
        for fn_idx in range(len(reduce_fns))
    ]


def _calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    vote2vals: dict[Any, list[float]] = defaultdict(list)
    for item in data:
        vote2vals[item[vote_key]].append(float(item[val_key]))
    maj_vote = max(vote2vals, key=lambda key: len(vote2vals[key]))
    return vote2vals[maj_vote][0]


def process_validation_metrics(
    data_sources: list[str],
    sample_uids: list[str],
    infos_dict: dict[str, list[Any]],
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    data_src2uid2var2vals: dict[str, dict[str, dict[str, list[Any]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for sample_idx, data_source in enumerate(data_sources):
        uid = sample_uids[sample_idx]
        var2vals = data_src2uid2var2vals[data_source][uid]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])

    def gen_ns(n_resps: int) -> list[int]:
        if n_resps <= 1:
            return []
        ns = []
        n = 2
        while n < n_resps:
            ns.append(n)
            n *= 2
        ns.append(n_resps)
        return ns

    ns_cache: dict[int, list[int]] = {}
    data_src2uid2var2metric: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    for data_source, uid2var2vals in data_src2uid2var2vals.items():
        uid_dict = data_src2uid2var2metric.setdefault(data_source, {})
        for uid, var2vals in uid2var2vals.items():
            pred_vals = var2vals.get("pred")
            has_pred = pred_vals is not None
            var_dict = uid_dict.setdefault(uid, {})

            for var_name, var_vals in var2vals.items():
                if not var_vals or isinstance(var_vals[0], str) or var_vals[0] is None:
                    continue

                numeric_vals = [float(v) for v in var_vals]
                n_resps = len(numeric_vals)
                metric = {f"mean@{n_resps}": float(np.mean(numeric_vals))}

                if n_resps > 1:
                    metric[f"std@{n_resps}"] = float(np.std(numeric_vals))
                    ns_cache.setdefault(n_resps, gen_ns(n_resps))

                    for n in ns_cache[n_resps]:
                        (best_mean, best_std), (worst_mean, worst_std) = _bootstrap_metric(
                            data=numeric_vals,
                            subset_size=n,
                            reduce_fns=[np.max, np.min],
                            seed=seed,
                        )
                        metric[f"best@{n}/mean"] = best_mean
                        metric[f"best@{n}/std"] = best_std
                        metric[f"worst@{n}/mean"] = worst_mean
                        metric[f"worst@{n}/std"] = worst_std

                        if has_pred:
                            vote_data = [
                                {"val": val, "pred": pred}
                                for val, pred in zip(numeric_vals, pred_vals, strict=True)
                            ]
                            [(maj_mean, maj_std)] = _bootstrap_metric(
                                data=vote_data,
                                subset_size=n,
                                reduce_fns=[partial(_calc_maj_val, vote_key="pred", val_key="val")],
                                seed=seed,
                            )
                            metric[f"maj@{n}/mean"] = maj_mean
                            metric[f"maj@{n}/std"] = maj_std

                var_dict[var_name] = metric

    data_src2var2metric2uid_vals: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for data_source, uid2var2metric in data_src2uid2var2metric.items():
        for var2metric in uid2var2metric.values():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2uid_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for data_source, var2metric2uid_vals in data_src2var2metric2uid_vals.items():
        for var_name, metric2uid_vals in var2metric2uid_vals.items():
            for metric_name, uid_vals in metric2uid_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = float(np.mean(uid_vals))
    return data_src2var2metric2val


def _message_content_to_dump_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                pieces.append(str(item))
                continue
            if item.get("type") == "text":
                pieces.append(str(item.get("text", "")))
            elif item.get("type") == "image_url":
                pieces.append("[image]")
            elif item.get("type") == "video":
                pieces.append("[video]")
            else:
                pieces.append(f"[{item.get('type', 'content')}]")
        return "\n".join(piece for piece in pieces if piece).strip()
    return str(content)


def _tool_message_to_dump_text(message: dict[str, Any]) -> str:
    return _message_content_to_dump_text(message.get("content"))


def _messages_to_dump_input(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "unknown"))
        text = _message_content_to_dump_text(message.get("content"))
        parts.append(f"{role}\n{text}".rstrip())
    return "\n".join(parts).strip()


def _messages_to_dump_records(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for message in messages:
        records.append(
            {
                "role": message.get("role"),
                "content": _message_content_to_dump_text(message.get("content")),
                "tool_call_id": message.get("tool_call_id"),
            }
        )
    return records


def _write_rollout_dump(dump_dir: str, results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    root = Path(dump_dir)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault(result["benchmark"], []).append(result)

    for benchmark, items in grouped.items():
        benchmark_dir = root / benchmark
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        sample_path = benchmark_dir / f"{timestamp}.jsonl"
        lines: list[str] = []
        for item in items:
            metrics = dict(item.get("metrics", {}))
            entry = {
                "sample_id": item["sample_id"],
                "benchmark": item["benchmark"],
                "input": _messages_to_dump_input(item.get("prompt_messages", [])),
                "output": item.get("transcript", ""),
                "gts": item.get("ground_truth"),
                "score": item.get("score", 0.0),
                "step": "standalone_eval",
                "generation_idx": item.get("generation_idx", 0),
                "num_generations": item.get("num_generations", 1),
                "num_turns": item.get("num_turns", 0),
                "num_tool_calls": item.get("num_tool_calls", 0),
                "trajectory_response_tokens": item.get("trajectory_response_tokens", 0),
                "messages": _messages_to_dump_records(item.get("full_messages", [])),
                "tool_events": item.get("tool_events", []),
                **metrics,
            }
            lines.append(json.dumps(entry, ensure_ascii=False))
        sample_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    summary_path = root / f"{timestamp}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


async def _main_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI

    start_time = perf_counter()
    print(
        f"[eval] startup benchmarks={','.join(args.benchmarks)} max_samples_per_benchmark={args.max_samples_per_benchmark} "
        f"num_generations={args.num_generations} max_concurrency={args.max_concurrency}",
        file=sys.stderr,
        flush=True,
    )
    base_url = args.server_base_url.rstrip("/")
    client = AsyncOpenAI(api_key="None", base_url=base_url, timeout=float(args.request_timeout))
    print(f"[eval] resolving_model base_url={base_url}", file=sys.stderr, flush=True)
    model_name = await _resolve_model_name(client, args.model)
    print(f"[eval] resolved_model={model_name}", file=sys.stderr, flush=True)
    print(f"[eval] loading_tool_config={args.tool_config}", file=sys.stderr, flush=True)
    tool_runtime = ToolRuntime(args.tool_config)
    deepeyes_config_path = "/NHNHOME/OSWorld/recipe/deepeyes/configs/deepeyes_multiturn_grpo.yaml"
    token_counter = TokenCounter(
        server_base_url=base_url,
        model_name=model_name,
        deepeyes_config_path=deepeyes_config_path,
    )
    print(f"[eval] loading_samples data_root={args.data_root}", file=sys.stderr, flush=True)
    samples = iter_samples(
        benchmark_names=args.benchmarks,
        data_root=args.data_root,
        max_samples_per_benchmark=args.max_samples_per_benchmark,
    )
    total_generations = len(samples) * int(args.num_generations)
    print(
        f"[eval] loaded_samples={len(samples)} num_generations={args.num_generations} "
        f"total_generations={total_generations} max_concurrency={args.max_concurrency} "
        f"request_mode=openai input=vision benchmark_prompt=official tool_mode=enabled "
        f"elapsed={perf_counter() - start_time:.2f}s",
        file=sys.stderr,
        flush=True,
    )

    semaphore = asyncio.Semaphore(max(1, int(args.max_concurrency)))
    results: list[dict[str, Any]] = []

    async def _bounded(sample: BenchmarkSample, generation_idx: int) -> dict[str, Any]:
        async with semaphore:
            try:
                return await run_sample(
                    client=client,
                    model_name=model_name,
                    sample=sample,
                    tool_runtime=tool_runtime,
                    max_turns=args.max_turns,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    response_length_budget=args.response_length_budget,
                    max_tool_response_length=args.max_tool_response_length,
                    tool_response_truncate_side=args.tool_response_truncate_side,
                    generation_idx=generation_idx,
                    num_generations=args.num_generations,
                    token_counter=token_counter,
                )
            except Exception as exc:
                return {
                    "sample_id": sample.sample_id,
                    "benchmark": sample.benchmark,
                    "ground_truth": sample.ground_truth,
                    "generation_idx": generation_idx,
                    "num_generations": args.num_generations,
                    "score": 0.0,
                    "metrics": {
                        "score": 0.0,
                        "acc": 0.0,
                        "format_error": 1.0,
                        "answer_text": "",
                        "benchmark": sample.benchmark,
                        "runtime_error": type(exc).__name__,
                        "runtime_error_message": str(exc),
                    },
                    "num_turns": 0,
                    "num_tool_calls": 0,
                    "transcript": "",
                    "prompt_messages": json.loads(json.dumps(sample.messages)),
                    "full_messages": json.loads(json.dumps(sample.messages)),
                    "tool_events": [],
                    "trajectory_response_tokens": 0,
                }

    completed_generations = 0
    tasks = [
        asyncio.create_task(_bounded(sample, generation_idx))
        for sample in samples
        for generation_idx in range(args.num_generations)
    ]
    print(f"[eval] scheduled_tasks={len(tasks)}", file=sys.stderr, flush=True)
    for task in asyncio.as_completed(tasks):
        result = await task
        results.append(result)
        completed_generations += 1
        if (
            args.progress_every > 0
            and (completed_generations % args.progress_every == 0 or completed_generations == total_generations)
        ):
            print(
                f"[eval] completed={completed_generations}/{total_generations} "
                f"latest_sample={result.get('sample_id')} generation_idx={result.get('generation_idx')} "
                f"elapsed={perf_counter() - start_time:.2f}s",
                file=sys.stderr,
                flush=True,
            )

    summary = summarize(results)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.output_jsonl:
        output_path = Path(args.output_jsonl)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.rollout_dump_dir:
        _write_rollout_dump(args.rollout_dump_dir, results, summary)
    return 0


def main() -> int:
    args = _parse_args()
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
