from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]

from WebOSWorld.search_r1_like import preprocess_search_r1_dataset as preprocess_mod
from WebOSWorld.search_r1_like import reward_fn_search_r1 as reward_mod


class _FakeJudgeResponse:
    def __init__(self, output_text: str):
        self.output_text = output_text


class _FakeResponsesAPI:
    def __init__(self, requests: list[dict], output_text: str):
        self._requests = requests
        self._output_text = output_text

    async def create(self, **request):
        self._requests.append(request)
        return _FakeJudgeResponse(self._output_text)


class _FakeAsyncOpenAIClient:
    def __init__(self, *, requests: list[dict], timeouts: list[float], output_text: str, **kwargs):
        self.requests = requests
        self.timeouts = timeouts
        self.kwargs = kwargs
        self._output_text = output_text
        self.responses = _FakeResponsesAPI(self.requests, self._output_text)

    def with_options(self, *, timeout: float):
        self.timeouts.append(timeout)
        return _FakeAsyncOpenAIClient(
            requests=self.requests,
            timeouts=self.timeouts,
            output_text=self._output_text,
            **self.kwargs,
        )


@pytest.fixture(autouse=True)
def _reset_search_r1_reward_state(monkeypatch):
    monkeypatch.setattr(reward_mod, "_ENV_LOADED", False)
    monkeypatch.setattr(reward_mod, "_ASYNC_OPENAI_CLIENT", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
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
async def test_compute_score_llm_judge_loads_env_and_calls_gpt_54_mini(monkeypatch, tmp_path: Path):
    requests: list[dict] = []
    timeouts: list[float] = []
    client_kwargs: list[dict] = []

    def _fake_async_openai(**kwargs):
        client_kwargs.append(kwargs)
        return _FakeAsyncOpenAIClient(
            requests=requests,
            timeouts=timeouts,
            output_text='{"correct": true, "reason": "alias accepted"}',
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
        dotenv_path=str(env_file),
        llm_judge_timeout_seconds=12.5,
    )

    assert score == 1.0
    assert client_kwargs == [{"api_key": "sk-search-r1", "base_url": "https://judge.example/v1"}]
    assert timeouts == [12.5]
    assert len(requests) == 1
    request = requests[0]
    assert request["model"] == "gpt-5.4-mini"
    assert request["store"] is False
    assert request["reasoning"] == {"effort": "medium"}
    assert request["max_output_tokens"] == 256
    assert request["input"][0]["role"] == "system"
    assert "Ground-truth answers:" in request["input"][1]["content"]
    assert "Paris, France" in request["input"][1]["content"]


@pytest.mark.asyncio
async def test_compute_score_llm_judge_parses_json_embedded_in_text(monkeypatch, tmp_path: Path):
    def _fake_async_openai(**kwargs):
        return _FakeAsyncOpenAIClient(
            requests=[],
            timeouts=[],
            output_text='Judge result:\n```json\n{"correct": "true", "reason": "equivalent"}\n```',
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
        dotenv_path=str(env_file),
    )

    assert score == 1.0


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
