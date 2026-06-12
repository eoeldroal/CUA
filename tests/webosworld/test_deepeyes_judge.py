from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from WebOSWorld.DeepEyes.deepeyes_common.judge import (
    DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_JUDGE_RETRY_DELAYS_SECONDS,
    DeepeyesJudgeRequest,
    DeepeyesJudgeVerdict,
    _get_judge_client,
    build_deepeyes_judge_request,
    judge_deepeyes_answer,
)


def test_deepeyes_judge_request_uses_responses_api_contract():
    request = build_deepeyes_judge_request(
        question="Is the countertop tan or blue?",
        ground_truth="The countertop is tan.",
        answer_text="tan",
    )

    payload = request.to_responses_parse_kwargs()

    assert request == DeepeyesJudgeRequest.model_validate(request.model_dump())
    assert payload["model"] == "gpt-5.4-mini"
    assert payload["store"] is False
    assert payload["reasoning"] == {"effort": "medium"}
    assert payload["max_output_tokens"] == 16384
    assert "temperature" not in payload
    assert payload["text_format"] is DeepeyesJudgeVerdict
    assert payload["input"][0]["role"] == "system"
    assert payload["input"][1]["role"] == "user"
    assert "You are an expert evaluator." in payload["input"][0]["content"]
    assert "**Example 1:**" in payload["input"][1]["content"]
    assert "[Your Judgement]: CORRECT" in payload["input"][1]["content"]
    assert "[Your Judgement]: INCORRECT" in payload["input"][1]["content"]
    assert "[Question]: Is the countertop tan or blue?" in payload["input"][1]["content"]


def test_deepeyes_judge_parses_structured_output(monkeypatch):
    calls = []

    class FakeResponses:
        def parse(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                output_parsed=DeepeyesJudgeVerdict(judgement="CORRECT"),
                output=[],
                output_text='{"judgement":"CORRECT"}',
                status="completed",
                incomplete_details=None,
            )

    class FakeClient:
        responses = FakeResponses()

    monkeypatch.setattr("WebOSWorld.DeepEyes.deepeyes_common.judge._judge_client", FakeClient())

    verdict = judge_deepeyes_answer(
        question="Is the countertop tan or blue?",
        ground_truth="The countertop is tan.",
        answer_text="tan",
    )

    assert verdict == DeepeyesJudgeVerdict(judgement="CORRECT")
    assert len(calls) == 1
    assert "temperature" not in calls[0]


def test_deepeyes_judge_raises_cleanly_on_refusal(monkeypatch):
    class RefusalItem:
        type = "refusal"
        refusal = "I cannot comply with that request."

    class MessageOutput:
        type = "message"
        content = [RefusalItem()]

    class FakeResponses:
        def parse(self, **kwargs):
            return SimpleNamespace(
                output_parsed=None,
                output=[MessageOutput()],
                output_text=None,
                status="completed",
                incomplete_details=None,
            )

    class FakeClient:
        responses = FakeResponses()

    monkeypatch.setattr("WebOSWorld.DeepEyes.deepeyes_common.judge._judge_client", FakeClient())

    with pytest.raises(RuntimeError, match="refusals="):
        judge_deepeyes_answer(
            question="Is the countertop tan or blue?",
            ground_truth="The countertop is tan.",
            answer_text="tan",
        )


def test_deepeyes_judge_client_uses_explicit_timeout_and_disables_sdk_retry(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("WebOSWorld.DeepEyes.deepeyes_common.judge._judge_client", None)
    monkeypatch.setattr("WebOSWorld.DeepEyes.deepeyes_common.judge.OpenAI", FakeOpenAI)

    _get_judge_client()

    assert captured["api_key"] == "test-key"
    assert captured["max_retries"] == 0
    assert captured["timeout"].connect == DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS


def test_deepeyes_judge_retries_retryable_errors(monkeypatch):
    calls = []
    sleeps = []

    class RetryableJudgeError(Exception):
        pass

    class FakeResponses:
        def parse(self, **kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise RetryableJudgeError("temporary failure")
            return SimpleNamespace(
                output_parsed=DeepeyesJudgeVerdict(judgement="CORRECT"),
                output=[],
                output_text='{"judgement":"CORRECT"}',
                status="completed",
                incomplete_details=None,
            )

    class FakeClient:
        responses = FakeResponses()

    monkeypatch.setattr("WebOSWorld.DeepEyes.deepeyes_common.judge._judge_client", FakeClient())
    monkeypatch.setattr("WebOSWorld.DeepEyes.deepeyes_common.judge._is_retryable_judge_error", lambda exc: True)
    monkeypatch.setattr("WebOSWorld.DeepEyes.deepeyes_common.judge.time.sleep", sleeps.append)

    verdict = judge_deepeyes_answer(
        question="Is the countertop tan or blue?",
        ground_truth="The countertop is tan.",
        answer_text="tan",
    )

    assert verdict == DeepeyesJudgeVerdict(judgement="CORRECT")
    assert len(calls) == 3
    assert sleeps == list(DEFAULT_JUDGE_RETRY_DELAYS_SECONDS[:2])
