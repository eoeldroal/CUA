from types import SimpleNamespace

import pytest

from WebOSWorld.webgym_rl.qwen37_tau_client import (
    assistant_message_from_openai_message,
    load_dashscope_api_key,
    make_chat_completion_extra_body,
    normalize_openai_tool_call,
)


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


def test_normalize_openai_tool_call_parses_json_arguments_to_dict():
    tool_call = SimpleNamespace(
        type="function",
        function=SimpleNamespace(name="CLICK", arguments='{"coordinate": [531, 582]}'),
    )

    assert normalize_openai_tool_call(tool_call) == {
        "type": "function",
        "function": {
            "name": "CLICK",
            "arguments": {"coordinate": [531, 582]},
        },
    }


def test_normalize_openai_tool_call_rejects_malformed_arguments():
    tool_call = {
        "type": "function",
        "function": {"name": "CLICK", "arguments": '{"coordinate": [531, 582]'},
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
                function=SimpleNamespace(name="CLICK", arguments='{"coordinate": [100, 200]}'),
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
                    "name": "CLICK",
                    "arguments": {"coordinate": [100, 200]},
                },
            }
        ],
    }
