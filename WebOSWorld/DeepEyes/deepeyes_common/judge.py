from __future__ import annotations

import logging
import os
from typing import Any, Literal

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL = "gpt-5.4-mini"
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_MAX_OUTPUT_TOKENS = 16384

_judge_client: OpenAI | None = None


class DeepeyesJudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judgement: Literal["CORRECT", "INCORRECT"]


class DeepeyesJudgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = DEFAULT_JUDGE_MODEL
    reasoning_effort: Literal["minimal", "low", "medium", "high", "xhigh"] = DEFAULT_REASONING_EFFORT
    max_output_tokens: int = Field(default=DEFAULT_MAX_OUTPUT_TOKENS, ge=32, le=16384)
    system_prompt: str
    user_prompt: str

    def to_responses_parse_kwargs(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "store": False,
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": self.max_output_tokens,
            "input": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.user_prompt},
            ],
            "text_format": DeepeyesJudgeVerdict,
        }


def _extract_parsed_verdict(response: Any) -> DeepeyesJudgeVerdict:
    parsed = getattr(response, "output_parsed", None)
    if isinstance(parsed, DeepeyesJudgeVerdict):
        return parsed
    if parsed is not None:
        return DeepeyesJudgeVerdict.model_validate(parsed)

    refusal_messages: list[str] = []
    for output in getattr(response, "output", []) or []:
        if getattr(output, "type", None) != "message":
            continue
        for item in getattr(output, "content", []) or []:
            if getattr(item, "type", None) == "refusal":
                refusal_text = getattr(item, "refusal", None)
                if refusal_text:
                    refusal_messages.append(refusal_text)

    raise RuntimeError(
        "Deepeyes judge response did not produce a parsed structured output. "
        f"status={getattr(response, 'status', None)!r} "
        f"incomplete_details={getattr(response, 'incomplete_details', None)!r} "
        f"output_text={getattr(response, 'output_text', None)!r} "
        f"refusals={refusal_messages!r}"
    )


def _get_judge_client() -> OpenAI:
    global _judge_client

    if _judge_client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set for Deepeyes judge requests.")

        client_kwargs: dict[str, Any] = {"api_key": api_key}
        base_url = os.environ.get("OPENAI_BASE_URL")
        if base_url:
            client_kwargs["base_url"] = base_url
        _judge_client = OpenAI(**client_kwargs)

    return _judge_client


def build_deepeyes_judge_request(*, question: str, ground_truth: str, answer_text: str) -> DeepeyesJudgeRequest:
    system_prompt = (
        "You are an expert evaluator. Your task is to determine if a model's answer is semantically equivalent to a "
        "provided standard answer, given a specific question.\n"
        "Your evaluation must be strict. The model's answer is only correct if it fully matches the meaning of the "
        "standard answer.\n"
        'You must provide your final judgement as a single word: either "CORRECT" or "INCORRECT". Do not provide '
        "any explanation or other text."
    )
    user_prompt = (
        "I will provide a question, a standard answer, and a model's answer. You must evaluate if the model's "
        "answer is correct.\n\n"
        "---\n"
        "**Example 1:**\n"
        "[Question]: Is the countertop tan or blue?\n"
        "[Standard Answer]: The countertop is tan.\n"
        "[Model's Answer]: tan\n"
        "[Your Judgement]: CORRECT\n"
        "---\n"
        "**Example 2:**\n"
        "[Question]: Is the man phone both blue and closed?\n"
        "[Standard Answer]: Yes, the man phone is both blue and closed.\n"
        "[Model's Answer]: No.\n"
        "[Your Judgement]: INCORRECT\n"
        "---\n"
        "**Task:**\n"
        f"[Question]: {question}\n"
        f"[Standard Answer]: {ground_truth}\n"
        f"[Model's Answer]: {answer_text}\n"
        "[Your Judgement]:"
    )
    return DeepeyesJudgeRequest(system_prompt=system_prompt, user_prompt=user_prompt)


def judge_deepeyes_answer(*, question: str, ground_truth: str, answer_text: str) -> DeepeyesJudgeVerdict:
    request = build_deepeyes_judge_request(
        question=question,
        ground_truth=ground_truth,
        answer_text=answer_text,
    )
    client = _get_judge_client()
    response = client.responses.parse(**request.to_responses_parse_kwargs())
    verdict = _extract_parsed_verdict(response)
    logger.debug("Deepeyes judge judgement=%s", verdict.judgement)
    return verdict
