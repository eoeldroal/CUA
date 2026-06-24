from types import SimpleNamespace
import sys

import pytest

from WebOSWorld.tau.teacher_client import (
    TauTeacherClient,
    assistant_message_from_openai_message,
    default_base_url_for_provider,
    default_model_for_provider,
    load_dashscope_api_key,
    make_chat_completion_extra_body,
    normalize_openai_tool_call,
    resolve_qwen_tau_api_key,
)
from WebOSWorld.tau.runtime import canonicalize_assistant_for_pr451_sft


def test_load_dashscope_api_key_prefers_canonical_env_and_falls_back_to_workspace_typo(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "DASHSCAPE_API_KEY=typo-file-key",
                "DASHSCOPE_API_KEY=canonical-file-key",
            ]
        ),
        encoding="utf-8",
    )

    assert load_dashscope_api_key(env_file=env_file, environ={"DASHSCAPE_API_KEY": "typo-env-key"}) == "typo-env-key"
    assert (
        load_dashscope_api_key(
            env_file=env_file,
            environ={"DASHSCOPE_API_KEY": "canonical-env-key", "DASHSCAPE_API_KEY": "typo-env-key"},
        )
        == "canonical-env-key"
    )
    assert load_dashscope_api_key(env_file=env_file, environ={}) == "canonical-file-key"


def test_make_chat_completion_extra_body_keeps_reasoning_enabled_and_preserved():
    assert make_chat_completion_extra_body() == {
        "enable_thinking": True,
        "preserve_thinking": True,
    }


def test_make_chat_completion_extra_body_uses_sglang_chat_template_contract():
    assert make_chat_completion_extra_body(provider="sglang") == {
        "chat_template_kwargs": {
            "enable_thinking": True,
        },
    }


def test_resolve_qwen_tau_api_key_keeps_dashscope_required_but_uses_empty_for_sglang(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("DASHSCOPE_API_KEY=dashscope-file-key\n", encoding="utf-8")

    assert resolve_qwen_tau_api_key(provider="dashscope", env_file=env_file, environ={}) == "dashscope-file-key"
    assert resolve_qwen_tau_api_key(provider="sglang", env_file=tmp_path / "missing.env", environ={}) == "EMPTY"
    assert resolve_qwen_tau_api_key(provider="sglang", api_key="custom-local-key", environ={}) == "custom-local-key"


def test_provider_defaults_keep_dashscope_and_support_local_sglang():
    assert default_base_url_for_provider("dashscope").startswith("https://")
    assert default_model_for_provider("dashscope").startswith("qwen3.7")
    assert default_base_url_for_provider("sglang") == "http://127.0.0.1:30000/v1"
    assert default_model_for_provider("sglang") == "nvidia/Qwen3.5-397B-A17B-NVFP4"


def test_tau_client_sends_sglang_thinking_extra_body_without_dashscope_fields(monkeypatch):
    calls = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            role="assistant",
                            content="ready",
                            reasoning_content="I should answer briefly.",
                            tool_calls=[],
                        )
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=_FakeOpenAI))

    client = TauTeacherClient(
        provider="sglang",
        api_key="EMPTY",
        base_url="http://127.0.0.1:30000/v1",
        model="nvidia/Qwen3.5-397B-A17B-NVFP4",
    )
    assistant, _ = client.complete(
        messages=[{"role": "user", "content": "Say ready."}],
        temperature=0.6,
        top_p=0.95,
        max_tokens=16,
    )

    assert assistant["reasoning_content"] == "I should answer briefly."
    assert calls[0]["temperature"] == 0.6
    assert calls[0]["top_p"] == 0.95
    assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert "enable_thinking" not in calls[0]["extra_body"]
    assert "preserve_thinking" not in calls[0]["extra_body"]


def test_normalize_openai_tool_call_parses_json_arguments_to_dict():
    tool_call = SimpleNamespace(
        type="function",
        function=SimpleNamespace(
            name="computer_use",
            arguments='{"action": "left_click", "coordinate": [531, 582]}',
        ),
    )

    assert normalize_openai_tool_call(tool_call) == {
        "type": "function",
        "function": {
            "name": "computer_use",
            "arguments": {"action": "left_click", "coordinate": [531, 582]},
        },
    }


def test_normalize_openai_tool_call_rejects_malformed_arguments():
    tool_call = {
        "type": "function",
        "function": {"name": "computer_use", "arguments": '{"action": "left_click", "coordinate": [531, 582]'},
    }

    with pytest.raises(ValueError, match="Invalid JSON tool-call arguments"):
        normalize_openai_tool_call(tool_call)


def test_assistant_message_from_openai_message_preserves_reasoning_and_tool_calls():
    message = SimpleNamespace(
        role="assistant",
        content="",
        reasoning_content="I should click the visible settings icon.",
        tool_calls=[
            SimpleNamespace(
                type="function",
                function=SimpleNamespace(
                    name="computer_use",
                    arguments='{"action": "left_click", "coordinate": [100, 200]}',
                ),
            )
        ],
    )

    assert assistant_message_from_openai_message(message) == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should click the visible settings icon.",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "computer_use",
                    "arguments": {"action": "left_click", "coordinate": [100, 200]},
                },
            }
        ],
    }


def test_canonicalize_assistant_for_pr451_sft_moves_tool_call_to_content_xml():
    assistant = {
        "role": "assistant",
        "content": "I will click the visible cell.",
        "reasoning_content": "The target is the highlighted cell.",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "computer_use",
                    "arguments": {"action": "left_click", "coordinate": [531, 582]},
                },
            }
        ],
    }

    canonical = canonicalize_assistant_for_pr451_sft(assistant)

    assert canonical["role"] == "assistant"
    assert canonical["reasoning_content"] == "The target is the highlighted cell.\nI will click the visible cell."
    assert "<tool_call>" not in canonical["reasoning_content"]
    assert canonical["content"] == "\n".join(
        [
            "<tool_call>",
            "<function=computer_use>",
            "<parameter=action>",
            "left_click",
            "</parameter>",
            "<parameter=coordinate>",
            "[531, 582]",
            "</parameter>",
            "</function>",
            "</tool_call>",
        ]
    )
    assert "tool_calls" not in canonical
