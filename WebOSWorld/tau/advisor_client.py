"""Anthropic advisor client for advisor-distilled tau* collection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping


DEFAULT_ANTHROPIC_ADVISOR_MODEL = "claude-opus-4-8"
ANTHROPIC_ENV = "ANTHROPIC_API_KEY"


def _read_env_file(env_file: str | os.PathLike[str] | None) -> dict[str, str]:
    if env_file is None:
        return {}
    path = Path(env_file).expanduser()
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            values[key] = value
    return values


def load_anthropic_api_key(
    *,
    env_file: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    env = os.environ if environ is None else environ
    env_file_values = _read_env_file(env_file)
    for source in (env, env_file_values):
        value = source.get(ANTHROPIC_ENV)
        if value:
            return str(value).strip()
    raise RuntimeError(f"Missing Anthropic API key. Set {ANTHROPIC_ENV}.")


def _split_data_url(data_url: str) -> tuple[str, str]:
    header, separator, encoded = data_url.partition(",")
    if separator != "," or not encoded:
        raise ValueError("image data URL must contain a base64 payload")
    prefix = "data:"
    suffix = ";base64"
    if not header.startswith(prefix) or not header.endswith(suffix):
        raise ValueError("image data URL must use data:<media_type>;base64,<payload> format")
    media_type = header[len(prefix) : -len(suffix)]
    if not media_type:
        raise ValueError("image data URL is missing media type")
    return media_type, encoded


def _get_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _extract_advisor_text(response: Any) -> str:
    if _get_field(response, "stop_reason") == "max_tokens":
        raise ValueError("Anthropic advisor response was truncated at max_tokens")
    text_parts = []
    for block in _get_field(response, "content", []) or []:
        if _get_field(block, "type") == "text":
            text = _get_field(block, "text")
            if isinstance(text, str) and text.strip():
                text_parts.append(text.strip())
    advice = "\n\n".join(text_parts).strip()
    if not advice:
        raise ValueError("Anthropic advisor response did not contain non-empty text advice")
    return advice


def _message_to_transcript_line(message: Mapping[str, Any]) -> str:
    role = str(message.get("role", "unknown"))
    content = message.get("content")
    if isinstance(content, list):
        content_text = json.dumps(content, ensure_ascii=False)
    else:
        content_text = str(content or "")
    reasoning = message.get("reasoning_content")
    tool_calls = message.get("tool_calls")
    parts = [f"role={role}", f"content={content_text}"]
    if reasoning:
        parts.append(f"reasoning_content={reasoning}")
    if tool_calls:
        parts.append(f"tool_calls={json.dumps(tool_calls, ensure_ascii=False)}")
    return " | ".join(parts)


def _format_advisor_transcript(
    *,
    task_id: str,
    instruction: str,
    trajectory_messages: list[dict[str, Any]],
    trajectory_actions: list[list[dict[str, Any]]],
    observations: list[dict[str, Any]],
    qwen_draft: dict[str, Any],
) -> str:
    lines = [
        "Review the current WebOS spreadsheet trajectory and Qwen's proposed next action.",
        "Give concise advice for the next step.",
        "Focus on exact cells/ranges, formulas, formatting, repeated mistakes, and whether Qwen should continue or call DONE.",
        "Do not call tools. Only provide advice.",
        "",
        f"task_id: {task_id}",
        f"instruction: {instruction}",
        "",
        "trajectory_messages:",
    ]
    lines.extend(f"{index}. {_message_to_transcript_line(message)}" for index, message in enumerate(trajectory_messages))
    lines.extend(
        [
            "",
            f"executed_actions: {json.dumps(trajectory_actions, ensure_ascii=False)}",
            "",
            "observation_texts:",
        ]
    )
    for observation in observations:
        lines.append(
            f"turn {observation.get('turn_index')}: {observation.get('observation_text') or ''}"
        )
    lines.extend(
        [
            "",
            "qwen_proposed_next_action:",
            json.dumps(qwen_draft, ensure_ascii=False),
        ]
    )
    return "\n".join(lines)


class AnthropicAdvisorClient:
    """Native Anthropic client that returns free-form trajectory advice."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_ANTHROPIC_ADVISOR_MODEL,
        timeout: float = 120.0,
        thinking_display: str = "summarized",
        effort: str = "high",
        max_tokens: int = 8192,
    ):
        from anthropic import Anthropic

        self.client = Anthropic(api_key=api_key, timeout=timeout)
        self.model = model
        self.thinking_display = thinking_display
        self.effort = effort
        self.max_tokens = int(max_tokens)

    def advise(
        self,
        *,
        task_id: str,
        instruction: str,
        trajectory_messages: list[dict[str, Any]],
        trajectory_actions: list[list[dict[str, Any]]],
        observations: list[dict[str, Any]],
        qwen_draft: dict[str, Any],
    ) -> str:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": _format_advisor_transcript(
                    task_id=task_id,
                    instruction=instruction,
                    trajectory_messages=trajectory_messages,
                    trajectory_actions=trajectory_actions,
                    observations=observations,
                    qwen_draft=qwen_draft,
                ),
            }
        ]
        for observation in observations:
            image_data_url = observation.get("image_data_url")
            if not image_data_url:
                continue
            media_type, data = _split_data_url(str(image_data_url))
            content.append({"type": "text", "text": f"Observation screenshot for turn {observation.get('turn_index')}:"})
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": data,
                    },
                }
            )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=(
                "Review the trajectory and proposed next action. Return concise advice only. "
                "Do not call tools and do not include hidden chain-of-thought."
            ),
            messages=[{"role": "user", "content": content}],
            thinking={"type": "adaptive", "display": self.thinking_display},
            output_config={"effort": self.effort},
        )
        return _extract_advisor_text(response)
