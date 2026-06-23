"""OpenAI-compatible teacher client helpers for WebOSWorld tau* collection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Literal, Mapping, cast

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

DEFAULT_DASHSCOPE_BASE_URL = "https://ws-u5nflb1ueww7lqaw.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_DASHSCOPE_MODEL = "qwen3.7-max-2026-06-08"
DEFAULT_LOCAL_SGLANG_BASE_URL = "http://127.0.0.1:30000/v1"
DEFAULT_LOCAL_SGLANG_MODEL = "nvidia/Qwen3.5-397B-A17B-NVFP4"
CANONICAL_DASHSCOPE_ENV = "DASHSCOPE_API_KEY"
WORKSPACE_DASHSCAPE_ENV = "DASHSCAPE_API_KEY"
TauTeacherProvider = Literal["dashscope", "sglang"]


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


def load_dashscope_api_key(
    *,
    env_file: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Load the DashScope key without touching OPENAI_API_KEY."""

    env = os.environ if environ is None else environ
    env_file_values = _read_env_file(env_file)
    for source in (env, env_file_values):
        for key_name in (CANONICAL_DASHSCOPE_ENV, WORKSPACE_DASHSCAPE_ENV):
            value = source.get(key_name)
            if value:
                return str(value).strip()
    raise RuntimeError(
        f"Missing DashScope API key. Set {CANONICAL_DASHSCOPE_ENV} or {WORKSPACE_DASHSCAPE_ENV}."
    )


def normalize_tau_teacher_provider(provider: str) -> TauTeacherProvider:
    normalized = provider.strip().lower()
    if normalized not in {"dashscope", "sglang"}:
        raise ValueError(f"Unsupported tau teacher provider {provider!r}; expected 'dashscope' or 'sglang'")
    return cast(TauTeacherProvider, normalized)


def default_base_url_for_provider(provider: str) -> str:
    provider = normalize_tau_teacher_provider(provider)
    if provider == "sglang":
        return DEFAULT_LOCAL_SGLANG_BASE_URL
    return DEFAULT_DASHSCOPE_BASE_URL


def default_model_for_provider(provider: str) -> str:
    provider = normalize_tau_teacher_provider(provider)
    if provider == "sglang":
        return DEFAULT_LOCAL_SGLANG_MODEL
    return DEFAULT_DASHSCOPE_MODEL


def resolve_qwen_tau_api_key(
    *,
    provider: str,
    api_key: str | None = None,
    env_file: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    if api_key:
        return api_key.strip()
    provider = normalize_tau_teacher_provider(provider)
    if provider == "sglang":
        return "EMPTY"
    return load_dashscope_api_key(env_file=env_file, environ=environ)


def make_chat_completion_extra_body(
    *,
    provider: str = "dashscope",
    enable_thinking: bool = True,
    preserve_thinking: bool = True,
) -> dict[str, Any]:
    provider = normalize_tau_teacher_provider(provider)
    if provider == "sglang":
        return {
            "chat_template_kwargs": {
                "enable_thinking": bool(enable_thinking),
            },
        }
    return {
        "enable_thinking": bool(enable_thinking),
        "preserve_thinking": bool(preserve_thinking),
    }


def _get_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


class TauToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = "function"
    function: dict[str, Any]

    @field_validator("type")
    @classmethod
    def _require_function_type(cls, value: str) -> str:
        if value != "function":
            raise ValueError(f"Only function tool calls are supported, got {value!r}")
        return value

    @field_validator("function")
    @classmethod
    def _validate_function(cls, value: dict[str, Any]) -> dict[str, Any]:
        name = value.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool call function.name must be a non-empty string")
        arguments = value.get("arguments")
        if not isinstance(arguments, dict):
            raise ValueError("Tool call function.arguments must be a dict after normalization")
        return {"name": name.strip(), "arguments": arguments}


class TauAssistantMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = "assistant"
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[TauToolCall] | None = None

    @field_validator("role")
    @classmethod
    def _require_assistant_role(cls, value: str) -> str:
        if value != "assistant":
            raise ValueError(f"Expected assistant message, got role={value!r}")
        return value

    @model_validator(mode="after")
    def _drop_empty_optional_fields(self) -> TauAssistantMessage:
        if self.reasoning_content == "":
            self.reasoning_content = None
        if self.tool_calls == []:
            self.tool_calls = None
        return self


def normalize_openai_tool_call(tool_call: Any) -> dict[str, Any]:
    call_type = _get_field(tool_call, "type", "function") or "function"
    function = _get_field(tool_call, "function")
    if function is None:
        raise ValueError("OpenAI tool call is missing function")

    name = _get_field(function, "name")
    raw_arguments = _get_field(function, "arguments", {})
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON tool-call arguments for {name!r}: {exc}") from exc
    elif isinstance(raw_arguments, Mapping):
        arguments = dict(raw_arguments)
    else:
        raise ValueError(
            f"Tool-call arguments for {name!r} must be JSON string or dict, got {type(raw_arguments).__name__}"
        )

    return TauToolCall.model_validate(
        {
            "type": call_type,
            "function": {
                "name": name,
                "arguments": arguments,
            },
        }
    ).model_dump(exclude_none=True)


def assistant_message_from_openai_message(message: Any) -> dict[str, Any]:
    tool_calls = _get_field(message, "tool_calls") or []
    normalized_tool_calls = [normalize_openai_tool_call(tool_call) for tool_call in tool_calls]
    assistant = TauAssistantMessage.model_validate(
        {
            "role": _get_field(message, "role", "assistant"),
            "content": _get_field(message, "content") or "",
            "reasoning_content": _get_field(message, "reasoning_content"),
            "tool_calls": normalized_tool_calls or None,
        }
    )
    return assistant.model_dump(exclude_none=True)


class TauTeacherClient:
    """Thin OpenAI-compatible client wrapper for Qwen tau* collection."""

    def __init__(
        self,
        *,
        api_key: str,
        provider: str = "dashscope",
        base_url: str = DEFAULT_DASHSCOPE_BASE_URL,
        model: str = DEFAULT_DASHSCOPE_MODEL,
        timeout: float = 120.0,
    ):
        from openai import OpenAI

        self.provider = normalize_tau_teacher_provider(provider)
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        top_p: float = 1.0,
        max_tokens: int = 512,
    ) -> tuple[dict[str, Any], Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            extra_body=make_chat_completion_extra_body(provider=self.provider),
        )
        message = response.choices[0].message
        return assistant_message_from_openai_message(message), response


def _computer_use_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "computer_use",
            "description": "A100-style computer-use action interface.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "key",
                            "type",
                            "mouse_move",
                            "left_click",
                            "left_click_drag",
                            "right_click",
                            "middle_click",
                            "double_click",
                            "triple_click",
                            "scroll",
                            "hscroll",
                            "wait",
                            "terminate",
                            "answer",
                        ],
                    },
                    "keys": {"type": "array"},
                    "text": {"type": "string"},
                    "coordinate": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 999},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "pixels": {"type": "number"},
                    "time": {"type": "number"},
                    "status": {"type": "string", "enum": ["success", "failure"]},
                },
                "required": ["action"],
            },
        },
    }


def _smoke_messages(mode: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    if mode == "tool":
        return (
            [
                {"role": "system", "content": "Use exactly one computer_use tool call when an action is required."},
                {
                    "role": "user",
                    "content": "A settings icon is centered at coordinate [123, 456]. Click it with action=left_click.",
                },
            ],
            [_computer_use_tool_schema()],
        )
    return (
        [
            {"role": "system", "content": "Answer briefly, but keep thinking enabled."},
            {"role": "user", "content": "Say the word ready."},
        ],
        None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the tau* teacher API contract.")
    parser.add_argument("--env-file", default="/NHNHOME/OSWorld/.env")
    parser.add_argument("--provider", choices=["dashscope", "sglang"], default="dashscope")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--mode", choices=["text", "tool"], default="tool")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()

    api_key = resolve_qwen_tau_api_key(provider=args.provider, api_key=args.api_key, env_file=args.env_file)
    base_url = args.base_url or default_base_url_for_provider(args.provider)
    model = args.model or default_model_for_provider(args.provider)
    client = TauTeacherClient(provider=args.provider, api_key=api_key, base_url=base_url, model=model)
    messages, tools = _smoke_messages(args.mode)
    assistant, response = client.complete(
        messages=messages,
        tools=tools,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    usage = getattr(response, "usage", None)
    print(
        json.dumps(
            {
                "model": getattr(response, "model", args.model),
                "mode": args.mode,
                "has_reasoning_content": bool(assistant.get("reasoning_content")),
                "reasoning_content_len": len(assistant.get("reasoning_content") or ""),
                "content_len": len(assistant.get("content") or ""),
                "tool_calls_len": len(assistant.get("tool_calls") or []),
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "usage": usage.model_dump() if hasattr(usage, "model_dump") else None,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
