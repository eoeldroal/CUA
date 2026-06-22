"""Reward function for Search-R1-style multi-turn QA.

Supports two mutually exclusive scoring modes:

- ``em``: exact-match scoring using the existing Search-R1 evaluator
- ``llm_judge``: correctness judged by an OpenAI model with Structured Outputs
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from pydantic import BaseModel

logger = logging.getLogger(__name__)

_DEFAULT_SCORING_MODE = "em"
_VALID_SCORING_MODES = {"em", "llm_judge"}
_DEFAULT_JUDGE_PROVIDER = "gemini"
_VALID_JUDGE_PROVIDERS = {"openai", "gemini"}
_DEFAULT_OPENAI_JUDGE_MODEL = "gpt-4o-mini"
_DEFAULT_GEMINI_JUDGE_MODEL = "gemini-2.5-flash-lite"
_DEFAULT_GEMINI_THINKING_LEVEL = "minimal"
_DEFAULT_GEMINI_THINKING_BUDGET = 0
_DEFAULT_JUDGE_REASONING_EFFORT = "low"
_DEFAULT_JUDGE_TEMPERATURE = 0.0
_DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS = 32.0
_DEFAULT_JUDGE_READ_TIMEOUT_SECONDS = 600.0
_DEFAULT_JUDGE_WRITE_TIMEOUT_SECONDS = 600.0
_DEFAULT_JUDGE_POOL_TIMEOUT_SECONDS = 600.0
_DEFAULT_JUDGE_TIMEOUT_SECONDS = _DEFAULT_JUDGE_READ_TIMEOUT_SECONDS
_DEFAULT_JUDGE_MAX_OUTPUT_TOKENS = 8192
_DEFAULT_JUDGE_RETRY_DELAYS_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0)
_DEFAULT_ENV_FILE = Path(__file__).with_name(".env")

_ENV_LOADED = False
_ASYNC_OPENAI_CLIENT = None
_GEMINI_CLIENTS: dict[tuple[str, str | None, float], Any] = {}


class _JudgeVerdict(BaseModel):
    correct: bool
    reason: str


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
- If the candidate answer contains additional factual claims beyond the core
  answer and any of those claims are wrong, mark it incorrect.
- For multi-hop or list-style questions, all required parts of the answer must
  be correct to mark it correct.
- Use only the provided question, ground-truth answers, and candidate answer.
"""

_JUDGE_USER_PROMPT_TEMPLATE = """\
Question:
{question}

Ground-truth answers:
{ground_truth}

Candidate final answer:
{candidate_answer}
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


def _render_ground_truth(ground_truth: Any) -> str:
    target = ground_truth.get("target") if isinstance(ground_truth, dict) else ground_truth
    if isinstance(target, (list, tuple, set)):
        items = [str(item).strip() for item in target if str(item).strip()]
    else:
        value = str(target).strip()
        items = [value] if value else []
    if not items:
        return "- "
    return "\n".join(f"- {item}" for item in items)


def _try_parse_judge_text(text: str | None) -> _JudgeVerdict | None:
    if not text:
        return None
    try:
        return _JudgeVerdict.model_validate_json(text)
    except Exception:
        return None


def _judge_response_json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "correct": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["correct", "reason"],
    }


def _extract_first_json_object(text: str | None) -> str | None:
    if not text:
        return None
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else None


def _parse_gemini_judge_response(response: Any) -> _JudgeVerdict:
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        if isinstance(parsed, _JudgeVerdict):
            return parsed
        if isinstance(parsed, dict):
            return _JudgeVerdict.model_validate(parsed)
        if isinstance(parsed, str):
            candidate = _try_parse_judge_text(parsed)
            if candidate is not None:
                return candidate

    text = getattr(response, "text", None)
    candidate = _try_parse_judge_text(text)
    if candidate is not None:
        return candidate

    json_fragment = _extract_first_json_object(text)
    if json_fragment is not None:
        try:
            return _JudgeVerdict.model_validate(json.loads(json_fragment))
        except Exception:
            pass

    raise ValueError(f"Unable to parse Gemini judge response: {text!r}")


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
        kwargs = {
            "api_key": api_key,
            "timeout": httpx.Timeout(
                connect=_DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS,
                read=_DEFAULT_JUDGE_READ_TIMEOUT_SECONDS,
                write=_DEFAULT_JUDGE_WRITE_TIMEOUT_SECONDS,
                pool=_DEFAULT_JUDGE_POOL_TIMEOUT_SECONDS,
            ),
            "max_retries": 0,
        }
        if base_url:
            kwargs["base_url"] = base_url
        _ASYNC_OPENAI_CLIENT = AsyncOpenAI(**kwargs)
    return _ASYNC_OPENAI_CLIENT


def _get_gemini_client(*, timeout_seconds: float):
    cache_key = (
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "",
        os.environ.get("GEMINI_BASE_URL"),
        float(timeout_seconds),
    )
    client = _GEMINI_CLIENTS.get(cache_key)
    if client is not None:
        return client

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("llm_judge provider=gemini requires the `google-genai` package.") from exc

    api_key = cache_key[0]
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not set for Gemini judge requests.")

    http_options_kwargs: dict[str, Any] = {
        "client_args": {
            "timeout": httpx.Timeout(
                connect=_DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS,
                read=float(timeout_seconds),
                write=float(timeout_seconds),
                pool=float(timeout_seconds),
            )
        }
    }
    if cache_key[1]:
        http_options_kwargs["base_url"] = cache_key[1]

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(**http_options_kwargs),
    )
    _GEMINI_CLIENTS[cache_key] = client
    return client


def _is_retryable_openai_judge_error(exc: Exception) -> bool:
    return isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError))


def _is_retryable_gemini_judge_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in {408, 429, 500, 502, 503, 504}:
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in {408, 429, 500, 502, 503, 504}:
        return True
    return False


def _model_supports_reasoning_config(model: str) -> bool:
    normalized = model.strip().lower()
    return normalized.startswith("gpt-5") or normalized.startswith("o")


def _build_gemini_thinking_config(*, model: str, types_module):
    normalized = model.strip().lower()
    if normalized.startswith("gemini-2.5"):
        return types_module.ThinkingConfig(thinking_budget=_DEFAULT_GEMINI_THINKING_BUDGET)
    return types_module.ThinkingConfig(thinking_level=_DEFAULT_GEMINI_THINKING_LEVEL)


def _normalize_scoring_mode(scoring_mode: str | None) -> str:
    mode = str(scoring_mode or _DEFAULT_SCORING_MODE).strip().lower()
    if mode not in _VALID_SCORING_MODES:
        raise ValueError(f"Invalid scoring_mode={scoring_mode!r}. Expected one of {sorted(_VALID_SCORING_MODES)}.")
    return mode


def _resolve_effective_scoring_mode(
    *,
    scoring_mode: str | None,
    validation_scoring_mode: str | None,
    extra_info: dict | None,
) -> str:
    if isinstance(extra_info, dict) and bool(extra_info.get("validate")) and validation_scoring_mode is not None:
        return _normalize_scoring_mode(validation_scoring_mode)
    return _normalize_scoring_mode(scoring_mode)


def _normalize_judge_provider(llm_judge_provider: str | None) -> str:
    provider = str(llm_judge_provider or _DEFAULT_JUDGE_PROVIDER).strip().lower()
    if provider not in _VALID_JUDGE_PROVIDERS:
        raise ValueError(
            f"Invalid llm_judge_provider={llm_judge_provider!r}. Expected one of {sorted(_VALID_JUDGE_PROVIDERS)}."
        )
    return provider


def _resolve_judge_model(*, provider: str, llm_judge_model: str | None) -> str:
    if llm_judge_model:
        return str(llm_judge_model).strip()
    if provider == "gemini":
        return _DEFAULT_GEMINI_JUDGE_MODEL
    return _DEFAULT_OPENAI_JUDGE_MODEL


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
    provider: str,
    model: str,
    question: str,
    candidate_answer: str | None,
    ground_truth: Any,
    timeout_seconds: float,
) -> float:
    if not candidate_answer:
        return 0.0

    if provider == "gemini":
        client = _get_gemini_client(timeout_seconds=float(timeout_seconds))
        try:
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("llm_judge provider=gemini requires the `google-genai` package.") from exc

        config = types.GenerateContentConfig(
            system_instruction=_JUDGE_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=_judge_response_json_schema(),
            temperature=_DEFAULT_JUDGE_TEMPERATURE,
            max_output_tokens=_DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
            thinking_config=_build_gemini_thinking_config(model=model, types_module=types),
        )

        def _send_gemini_request():
            return client.models.generate_content(
                model=model,
                contents=_JUDGE_USER_PROMPT_TEMPLATE.format(
                    question=question,
                    ground_truth=_render_ground_truth(ground_truth),
                    candidate_answer=candidate_answer,
                ),
                config=config,
            )
        loop = asyncio.get_running_loop()
        total_attempts = len(_DEFAULT_JUDGE_RETRY_DELAYS_SECONDS) + 1
        for attempt in range(total_attempts):
            try:
                response = await loop.run_in_executor(None, _send_gemini_request)
                parsed = _parse_gemini_judge_response(response)
                return float(parsed.correct)
            except Exception as exc:
                if not _is_retryable_gemini_judge_error(exc) or attempt >= len(_DEFAULT_JUDGE_RETRY_DELAYS_SECONDS):
                    logger.warning("Search-R1 judge request failed; treating as incorrect. error=%r", exc)
                    return 0.0
                delay = _DEFAULT_JUDGE_RETRY_DELAYS_SECONDS[attempt]
                logger.warning(
                    "Search-R1 judge request failed with %s on attempt %d/%d; retrying in %.1fs",
                    type(exc).__name__,
                    attempt + 1,
                    total_attempts,
                    delay,
                )
                await asyncio.sleep(delay)
        logger.warning("Search-R1 judge retry loop exited without a response; treating as incorrect.")
        return 0.0

    client = _get_async_openai_client()
    if timeout_seconds is not None:
        client = client.with_options(
            timeout=httpx.Timeout(
                connect=_DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS,
                read=float(timeout_seconds),
                write=float(timeout_seconds),
                pool=float(timeout_seconds),
            )
        )

    payload = {
        "model": model,
        "store": False,
        "temperature": _DEFAULT_JUDGE_TEMPERATURE,
        "max_output_tokens": _DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
        "input": [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _JUDGE_USER_PROMPT_TEMPLATE.format(
                    question=question,
                    ground_truth=_render_ground_truth(ground_truth),
                    candidate_answer=candidate_answer,
                ),
            },
        ],
        "text_format": _JudgeVerdict,
    }
    if _model_supports_reasoning_config(model):
        payload["reasoning"] = {"effort": _DEFAULT_JUDGE_REASONING_EFFORT}

    response = None
    total_attempts = len(_DEFAULT_JUDGE_RETRY_DELAYS_SECONDS) + 1
    for attempt in range(total_attempts):
        try:
            response = await client.responses.parse(**payload)
            break
        except Exception as exc:
            if not _is_retryable_openai_judge_error(exc) or attempt >= len(_DEFAULT_JUDGE_RETRY_DELAYS_SECONDS):
                logger.warning("Search-R1 judge request failed; treating as incorrect. error=%r", exc)
                return 0.0
            delay = _DEFAULT_JUDGE_RETRY_DELAYS_SECONDS[attempt]
            logger.warning(
                "Search-R1 judge request failed with %s on attempt %d/%d; retrying in %.1fs",
                type(exc).__name__,
                attempt + 1,
                total_attempts,
                delay,
            )
            await asyncio.sleep(delay)

    if response is None:  # pragma: no cover - defensive
        logger.warning("Search-R1 judge retry loop exited without a response; treating as incorrect.")
        return 0.0

    if getattr(response, "status", None) == "incomplete":
        logger.warning(
            "Search-R1 judge returned incomplete response; treating as incorrect. details=%r",
            getattr(response, "incomplete_details", None),
        )
        return 0.0

    for output in response.output:
        if output.type != "message":
            continue
        for item in output.content:
            if item.type == "refusal":
                logger.warning("Search-R1 judge refusal received; treating as incorrect.")
                return 0.0
            parsed = getattr(item, "parsed", None)
            if parsed is not None:
                return float(parsed.correct)
            if getattr(item, "type", None) == "output_text":
                fallback = _try_parse_judge_text(getattr(item, "text", None))
                if fallback is not None:
                    return float(fallback.correct)

    parsed_output = getattr(response, "output_parsed", None)
    if parsed_output is not None:
        return float(parsed_output.correct)

    fallback = _try_parse_judge_text(getattr(response, "output_text", None))
    if fallback is not None:
        return float(fallback.correct)

    logger.warning(
        "Could not parse structured judge verdict; treating as incorrect. status=%r response_id=%r output_text=%r",
        getattr(response, "status", None),
        getattr(response, "id", None),
        (getattr(response, "output_text", None) or "")[:512],
    )
    return 0.0


async def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict | None,
    scoring_mode: str = _DEFAULT_SCORING_MODE,
    validation_scoring_mode: str | None = None,
    dotenv_path: str | None = None,
    llm_judge_timeout_seconds: float = _DEFAULT_JUDGE_TIMEOUT_SECONDS,
    llm_judge_max_concurrency: int | None = None,
    llm_judge_provider: str = _DEFAULT_JUDGE_PROVIDER,
    llm_judge_model: str | None = None,
) -> float:
    del data_source
    del llm_judge_max_concurrency
    _load_env_file_once(dotenv_path)

    mode = _resolve_effective_scoring_mode(
        scoring_mode=scoring_mode,
        validation_scoring_mode=validation_scoring_mode,
        extra_info=extra_info,
    )
    if mode == "em":
        return _em_score(solution_str, ground_truth)
    provider = _normalize_judge_provider(llm_judge_provider)
    model = _resolve_judge_model(provider=provider, llm_judge_model=llm_judge_model)

    if not isinstance(extra_info, dict):
        extra_info = {}
    question = str(extra_info.get("question") or "").strip()
    if not question:
        raise ValueError("llm_judge mode requires extra_info['question'].")

    candidate_answer = _extract_candidate_answer(solution_str)
    return await _llm_judge_score(
        provider=provider,
        model=model,
        question=question,
        candidate_answer=candidate_answer,
        ground_truth=ground_truth,
        timeout_seconds=float(llm_judge_timeout_seconds),
    )


def merge_webgym_reward_extra_info(base: dict[str, Any] | None, patch: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(base or {})
    if isinstance(patch, dict):
        merged.update(patch)
    return merged


def pack_webgym_reward_extra_infos(
    reward_extra_infos: list[dict[str, Any] | None],
    *,
    template_non_tensor_batch: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    template_non_tensor_batch = template_non_tensor_batch or {}
    reward_extra_keys = sorted(
        {
            key
            for reward_extra_info in reward_extra_infos
            if isinstance(reward_extra_info, dict)
            for key in reward_extra_info
        }
    )
    non_tensor_batch: dict[str, np.ndarray] = {}
    for key in reward_extra_keys:
        existing_value = template_non_tensor_batch.get(key)
        target_dtype = existing_value.dtype if isinstance(existing_value, np.ndarray) else object
        non_tensor_batch[key] = np.array(
            [info.get(key) if isinstance(info, dict) else None for info in reward_extra_infos],
            dtype=target_dtype,
        )
    return non_tensor_batch, reward_extra_keys
