"""Reward function for Search-R1-style multi-turn QA.

Supports two mutually exclusive scoring modes:

- ``em``: exact-match scoring using the existing Search-R1 evaluator
- ``llm_judge``: correctness judged by ``gpt-5.4-mini``
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_SCORING_MODE = "em"
_VALID_SCORING_MODES = {"em", "llm_judge"}
_DEFAULT_JUDGE_MODEL = "gpt-5.4-mini"
_DEFAULT_JUDGE_REASONING_EFFORT = "medium"
_DEFAULT_JUDGE_TIMEOUT_SECONDS = 30.0
_DEFAULT_ENV_FILE = Path(__file__).with_name(".env")

_ENV_LOADED = False
_ASYNC_OPENAI_CLIENT = None

_JUDGE_SYSTEM_PROMPT = """\
You are a strict evaluator for question answering.

Decide whether the candidate answer is correct with respect to the provided
ground-truth answers.

Rules:
- Judge semantic correctness, not exact string equality.
- Accept aliases, paraphrases, and formatting differences when they preserve the
  same answer.
- If the candidate answer is missing, evasive, or only partially correct, mark
  it incorrect.
- Use only the provided question, ground-truth answers, and candidate answer.
- Return only valid JSON.
"""

_JUDGE_USER_PROMPT_TEMPLATE = """\
Question:
{question}

Ground-truth answers:
{ground_truth}

Candidate final answer:
{candidate_answer}

Return a JSON object with this schema:
{{
  "correct": true or false,
  "reason": "short explanation"
}}
"""


def _strip_optional_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _load_env_file_once(dotenv_path: str | os.PathLike[str] | None = None) -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return

    env_path = Path(dotenv_path or os.environ.get("SEARCH_R1_ENV_FILE") or _DEFAULT_ENV_FILE).expanduser()
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = _strip_optional_quotes(value)
            os.environ.setdefault(key, value)
    _ENV_LOADED = True


def _extract_json_object(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise
        return json.loads(text[start : end + 1])


def _get_async_openai_client():
    global _ASYNC_OPENAI_CLIENT
    if _ASYNC_OPENAI_CLIENT is None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("llm_judge mode requires the `openai` package to be installed.") from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Provide it via environment or Search-R1 .env.")

        base_url = os.environ.get("OPENAI_BASE_URL")
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        _ASYNC_OPENAI_CLIENT = AsyncOpenAI(**kwargs)
    return _ASYNC_OPENAI_CLIENT


def _normalize_scoring_mode(scoring_mode: str | None) -> str:
    mode = str(scoring_mode or _DEFAULT_SCORING_MODE).strip().lower()
    if mode not in _VALID_SCORING_MODES:
        raise ValueError(f"Invalid scoring_mode={scoring_mode!r}. Expected one of {sorted(_VALID_SCORING_MODES)}.")
    return mode


def _extract_candidate_answer(solution_str: str) -> str | None:
    from verl.utils.reward_score.search_r1_like_qa_em import extract_solution

    answer = extract_solution(solution_str=solution_str)
    if answer is None:
        return None
    answer = str(answer).strip()
    return answer or None


def _em_score(solution_str: str, ground_truth: Any) -> float:
    from verl.utils.reward_score.search_r1_like_qa_em import compute_score

    return float(compute_score(solution_str, ground_truth))


async def _llm_judge_score(
    *,
    question: str,
    candidate_answer: str | None,
    ground_truth: Any,
    timeout_seconds: float,
) -> float:
    if not candidate_answer:
        return 0.0

    client = _get_async_openai_client()
    if timeout_seconds is not None:
        client = client.with_options(timeout=float(timeout_seconds))

    response = await client.responses.create(
        model=_DEFAULT_JUDGE_MODEL,
        store=False,
        reasoning={"effort": _DEFAULT_JUDGE_REASONING_EFFORT},
        max_output_tokens=256,
        input=[
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _JUDGE_USER_PROMPT_TEMPLATE.format(
                    question=question,
                    ground_truth=json.dumps(ground_truth, ensure_ascii=False),
                    candidate_answer=candidate_answer,
                ),
            },
        ],
    )

    payload = _extract_json_object(response.output_text)
    correct = payload.get("correct")
    if isinstance(correct, bool):
        return float(correct)
    if isinstance(correct, str):
        normalized = correct.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return 1.0
        if normalized in {"false", "0", "no"}:
            return 0.0
    raise ValueError(f"Could not parse judge correctness from payload: {payload!r}")


async def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict | None,
    scoring_mode: str = _DEFAULT_SCORING_MODE,
    dotenv_path: str | None = None,
    llm_judge_timeout_seconds: float = _DEFAULT_JUDGE_TIMEOUT_SECONDS,
) -> float:
    del data_source
    _load_env_file_once(dotenv_path)

    mode = _normalize_scoring_mode(scoring_mode)
    if mode == "em":
        return _em_score(solution_str, ground_truth)

    if not isinstance(extra_info, dict):
        extra_info = {}
    question = str(extra_info.get("question") or "").strip()
    if not question:
        raise ValueError("llm_judge mode requires extra_info['question'].")

    candidate_answer = _extract_candidate_answer(solution_str)
    return await _llm_judge_score(
        question=question,
        candidate_answer=candidate_answer,
        ground_truth=ground_truth,
        timeout_seconds=float(llm_judge_timeout_seconds),
    )
