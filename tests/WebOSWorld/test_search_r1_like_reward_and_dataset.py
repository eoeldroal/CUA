from __future__ import annotations

import sys
import types as py_types
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]

from WebOSWorld.search_r1_like import preprocess_search_r1_dataset as preprocess_mod
from WebOSWorld.search_r1_like import reward_fn_search_r1 as reward_mod


def _make_parsed_response(parsed=None, *, refusal: str | None = None):
    content = []
    if refusal is not None:
        content.append(SimpleNamespace(type="refusal", refusal=refusal))
    elif parsed is not None:
        content.append(SimpleNamespace(type="output_text", parsed=parsed))
    return SimpleNamespace(
        output=[SimpleNamespace(type="message", content=content)],
        output_parsed=parsed,
    )


class _FakeResponsesAPI:
    def __init__(self, requests: list[dict], response_obj):
        self._requests = requests
        self._response_obj = response_obj

    async def parse(self, **request):
        self._requests.append(request)
        return self._response_obj


class _FakeAsyncOpenAIClient:
    def __init__(self, *, requests: list[dict], timeouts: list[object], response_obj, **kwargs):
        self.requests = requests
        self.timeouts = timeouts
        self.kwargs = kwargs
        self._response_obj = response_obj
        self.responses = _FakeResponsesAPI(self.requests, self._response_obj)

    def with_options(self, *, timeout):
        self.timeouts.append(timeout)
        return _FakeAsyncOpenAIClient(
            requests=self.requests,
            timeouts=self.timeouts,
            response_obj=self._response_obj,
            **self.kwargs,
        )


@pytest.fixture(autouse=True)
def _reset_search_r1_reward_state(monkeypatch):
    monkeypatch.setattr(reward_mod, "_ENV_LOADED", False)
    monkeypatch.setattr(reward_mod, "_ASYNC_OPENAI_CLIENT", None)
    monkeypatch.setattr(reward_mod, "_GEMINI_CLIENTS", {})
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("SEARCH_R1_ENV_FILE", raising=False)


def test_process_single_row_tags_search_r1_and_routes_tool_agent():
    row = pd.Series(
        {
            "question": "Which city is the capital of France?",
            "reward_model": {"ground_truth": {"target": ["Paris"]}},
            "data_source": "nq",
            "ability": "qa",
            "metadata": {"id": 7},
        }
    )

    processed = preprocess_mod._process_single_row(
        row,
        current_split_name="train",
        row_index=3,
        system_content=preprocess_mod.DEFAULT_SYSTEM_CONTENT,
        user_content_prefix=preprocess_mod.DEFAULT_USER_CONTENT_PREFIX,
    )

    assert processed["data_source"] == "searchR1_nq"
    assert processed["agent_name"] == "tool_agent"
    assert processed["prompt"][0] == {"role": "system", "content": preprocess_mod.DEFAULT_SYSTEM_CONTENT}
    assert "Which city is the capital of France?" in processed["prompt"][1]["content"]
    assert processed["extra_info"]["question"] == "Which city is the capital of France?"
    assert processed["extra_info"]["split"] == "train"
    assert processed["extra_info"]["index"] == 3
    assert processed["extra_info"]["need_tools_kwargs"] is True
    assert processed["extra_info"]["tools_kwargs"]["search"]["create_kwargs"] == {
        "ground_truth": {"target": ["Paris"]},
        "question": "Which city is the capital of France?",
        "data_source": "searchR1_nq",
    }


def test_process_single_row_falls_back_to_golden_answers_when_reward_model_missing():
    row = pd.Series(
        {
            "question": "Which planet is known as the Red Planet?",
            "golden_answers": ["Mars"],
            "data_source": "hotpotqa",
            "ability": "qa",
        }
    )

    processed = preprocess_mod._process_single_row(
        row,
        current_split_name="test",
        row_index=11,
        system_content=preprocess_mod.DEFAULT_SYSTEM_CONTENT,
        user_content_prefix=preprocess_mod.DEFAULT_USER_CONTENT_PREFIX,
    )

    assert processed["reward_model"] is None
    assert processed["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]["ground_truth"] == ["Mars"]
    assert processed["data_source"] == "searchR1_hotpotqa"


@pytest.mark.asyncio
async def test_compute_score_em_uses_existing_exact_match():
    score = await reward_mod.compute_score(
        data_source="searchR1_nq",
        solution_str="reasoning\n<answer>Paris</answer>",
        ground_truth={"target": ["Paris"]},
        extra_info={},
        scoring_mode="em",
    )

    assert score == 1.0


@pytest.mark.asyncio
async def test_compute_score_validation_scoring_mode_uses_em_and_skips_judge(monkeypatch):
    def _fail_async_openai(**kwargs):
        raise AssertionError("validation_scoring_mode=em should not call OpenAI judge")

    monkeypatch.setattr("openai.AsyncOpenAI", _fail_async_openai)

    score = await reward_mod.compute_score(
        data_source="searchR1_nq",
        solution_str="reasoning\n<answer>Paris</answer>",
        ground_truth={"target": ["Paris"]},
        extra_info={"validate": True},
        scoring_mode="llm_judge",
        validation_scoring_mode="em",
    )

    assert score == 1.0


@pytest.mark.asyncio
async def test_compute_score_llm_judge_loads_env_and_calls_gpt_4o_mini(monkeypatch, tmp_path: Path):
    requests: list[dict] = []
    timeouts: list[object] = []
    client_kwargs: list[dict] = []

    def _fake_async_openai(**kwargs):
        client_kwargs.append(kwargs)
        return _FakeAsyncOpenAIClient(
            requests=requests,
            timeouts=timeouts,
            response_obj=_make_parsed_response(
                reward_mod._JudgeVerdict(correct=True, reason="alias accepted")
            ),
            **kwargs,
        )

    monkeypatch.setattr("openai.AsyncOpenAI", _fake_async_openai)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-search-r1\nOPENAI_BASE_URL=https://judge.example/v1\n", encoding="utf-8")

    score = await reward_mod.compute_score(
        data_source="searchR1_nq",
        solution_str="scratchpad\n<answer>Paris, France</answer>",
        ground_truth={"target": ["Paris"]},
        extra_info={"question": "What is the capital of France?"},
        scoring_mode="llm_judge",
        llm_judge_provider="openai",
        dotenv_path=str(env_file),
        llm_judge_timeout_seconds=12.5,
    )

    assert score == 1.0
    assert len(client_kwargs) == 1
    assert client_kwargs[0]["api_key"] == "sk-search-r1"
    assert client_kwargs[0]["base_url"] == "https://judge.example/v1"
    assert client_kwargs[0]["max_retries"] == 0
    client_timeout = client_kwargs[0]["timeout"]
    assert isinstance(client_timeout, httpx.Timeout)
    assert client_timeout.connect == reward_mod._DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS
    assert client_timeout.read == reward_mod._DEFAULT_JUDGE_READ_TIMEOUT_SECONDS
    assert client_timeout.write == reward_mod._DEFAULT_JUDGE_WRITE_TIMEOUT_SECONDS
    assert client_timeout.pool == reward_mod._DEFAULT_JUDGE_POOL_TIMEOUT_SECONDS
    assert len(timeouts) == 1
    timeout_override = timeouts[0]
    assert isinstance(timeout_override, httpx.Timeout)
    assert timeout_override.connect == reward_mod._DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS
    assert timeout_override.read == 12.5
    assert timeout_override.write == 12.5
    assert timeout_override.pool == 12.5
    assert len(requests) == 1
    request = requests[0]
    assert request["model"] == "gpt-4o-mini"
    assert request["store"] is False
    assert request["temperature"] == 0.0
    assert "reasoning" not in request
    assert request["max_output_tokens"] == 8192
    assert request["text_format"] is reward_mod._JudgeVerdict
    assert request["input"][0]["role"] == "system"
    assert "Ground-truth answers:" in request["input"][1]["content"]
    assert "Paris, France" in request["input"][1]["content"]
    assert "Return a JSON object" not in request["input"][1]["content"]


@pytest.mark.asyncio
async def test_compute_score_llm_judge_uses_structured_verdict(monkeypatch, tmp_path: Path):
    def _fake_async_openai(**kwargs):
        return _FakeAsyncOpenAIClient(
            requests=[],
            timeouts=[],
            response_obj=_make_parsed_response(
                reward_mod._JudgeVerdict(correct=True, reason="equivalent")
            ),
            **kwargs,
        )

    monkeypatch.setattr("openai.AsyncOpenAI", _fake_async_openai)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-search-r1\n", encoding="utf-8")

    score = await reward_mod.compute_score(
        data_source="searchR1_hotpotqa",
        solution_str="<answer>Mars</answer>",
        ground_truth={"target": ["Mars"]},
        extra_info={"question": "Which planet is called the Red Planet?"},
        scoring_mode="llm_judge",
        llm_judge_provider="openai",
        dotenv_path=str(env_file),
    )

    assert score == 1.0


@pytest.mark.asyncio
async def test_compute_score_llm_judge_supports_gemini_provider(monkeypatch, tmp_path: Path):
    client_kwargs: list[dict] = []
    generate_calls: list[dict] = []

    class _FakeGenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeHttpOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeThinkingConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeModels:
        def generate_content(self, **kwargs):
            generate_calls.append(kwargs)
            return SimpleNamespace(text='{"correct": true, "reason": "semantic match"}')

    class _FakeGeminiClient:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)
            self.models = _FakeModels()

    fake_types_mod = py_types.ModuleType("google.genai.types")
    fake_types_mod.GenerateContentConfig = _FakeGenerateContentConfig
    fake_types_mod.HttpOptions = _FakeHttpOptions
    fake_types_mod.ThinkingConfig = _FakeThinkingConfig

    fake_genai_mod = py_types.ModuleType("google.genai")
    fake_genai_mod.Client = _FakeGeminiClient
    fake_genai_mod.types = fake_types_mod

    fake_google_mod = py_types.ModuleType("google")
    fake_google_mod.genai = fake_genai_mod

    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=gm-search-r1\n", encoding="utf-8")

    score = await reward_mod.compute_score(
        data_source="searchR1_nq",
        solution_str="<answer>Paris</answer>",
        ground_truth={"target": ["Paris"]},
        extra_info={"question": "What is the capital of France?"},
        scoring_mode="llm_judge",
        dotenv_path=str(env_file),
        llm_judge_provider="gemini",
        llm_judge_model="gemini-3.1-flash-lite",
        llm_judge_timeout_seconds=17.5,
    )

    assert score == 1.0
    assert len(client_kwargs) == 1
    assert client_kwargs[0]["api_key"] == "gm-search-r1"
    http_options = client_kwargs[0]["http_options"]
    assert isinstance(http_options, _FakeHttpOptions)
    timeout = http_options.kwargs["client_args"]["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == reward_mod._DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS
    assert timeout.read == 17.5
    assert timeout.write == 17.5
    assert timeout.pool == 17.5
    assert len(generate_calls) == 1
    request = generate_calls[0]
    assert request["model"] == "gemini-3.1-flash-lite"
    assert "Ground-truth answers:" in request["contents"]
    config = request["config"]
    assert isinstance(config, _FakeGenerateContentConfig)
    assert config.kwargs["system_instruction"] == reward_mod._JUDGE_SYSTEM_PROMPT
    assert config.kwargs["response_mime_type"] == "application/json"
    assert config.kwargs["response_schema"] is reward_mod._JudgeVerdict
    assert config.kwargs["temperature"] == 0.0
    assert config.kwargs["max_output_tokens"] == 8192
    thinking_config = config.kwargs["thinking_config"]
    assert isinstance(thinking_config, _FakeThinkingConfig)
    assert thinking_config.kwargs["thinking_level"] == "minimal"


def test_build_gemini_thinking_config_uses_budget_for_gemini_2_5():
    class _FakeThinkingConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_types = SimpleNamespace(ThinkingConfig=_FakeThinkingConfig)

    config = reward_mod._build_gemini_thinking_config(
        model="gemini-2.5-flash-lite",
        types_module=fake_types,
    )

    assert isinstance(config, _FakeThinkingConfig)
    assert config.kwargs["thinking_budget"] == 0
    assert "thinking_level" not in config.kwargs


@pytest.mark.asyncio
async def test_compute_score_llm_judge_returns_zero_without_answer_and_skips_client(monkeypatch):
    def _unexpected_client(*args, **kwargs):
        raise AssertionError("judge client should not be constructed when no <answer> exists")

    monkeypatch.setattr(reward_mod, "_get_async_openai_client", _unexpected_client)

    score = await reward_mod.compute_score(
        data_source="searchR1_hotpotqa",
        solution_str="No final answer tags here.",
        ground_truth={"target": ["Mars"]},
        extra_info={"question": "Which planet is called the Red Planet?"},
        scoring_mode="llm_judge",
    )

    assert score == 0.0


@pytest.mark.asyncio
async def test_compute_score_llm_judge_returns_zero_on_refusal(monkeypatch, tmp_path: Path):
    def _fake_async_openai(**kwargs):
        return _FakeAsyncOpenAIClient(
            requests=[],
            timeouts=[],
            response_obj=_make_parsed_response(refusal="I cannot judge this request."),
            **kwargs,
        )

    monkeypatch.setattr("openai.AsyncOpenAI", _fake_async_openai)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-search-r1\n", encoding="utf-8")

    score = await reward_mod.compute_score(
        data_source="searchR1_hotpotqa",
        solution_str="<answer>Mars</answer>",
        ground_truth={"target": ["Mars"]},
        extra_info={"question": "Which planet is called the Red Planet?"},
        scoring_mode="llm_judge",
        llm_judge_provider="openai",
        dotenv_path=str(env_file),
    )

    assert score == 0.0


@pytest.mark.asyncio
async def test_compute_score_llm_judge_requires_question():
    with pytest.raises(ValueError, match=r"extra_info\['question'\]"):
        await reward_mod.compute_score(
            data_source="searchR1_nq",
            solution_str="<answer>Paris</answer>",
            ground_truth={"target": ["Paris"]},
            extra_info={},
            scoring_mode="llm_judge",
        )


@pytest.mark.asyncio
async def test_compute_score_rejects_invalid_scoring_mode():
    with pytest.raises(ValueError, match="Invalid scoring_mode"):
        await reward_mod.compute_score(
            data_source="searchR1_nq",
            solution_str="<answer>Paris</answer>",
            ground_truth={"target": ["Paris"]},
            extra_info={"question": "What is the capital of France?"},
            scoring_mode="hybrid",
        )
