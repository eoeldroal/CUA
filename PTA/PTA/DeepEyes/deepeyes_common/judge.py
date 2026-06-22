from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL = "gemini-2.5-flash-lite"
DEFAULT_MAX_OUTPUT_TOKENS = 16384
DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS = 32.0
DEFAULT_JUDGE_READ_TIMEOUT_SECONDS = 600.0
DEFAULT_JUDGE_WRITE_TIMEOUT_SECONDS = 600.0
DEFAULT_JUDGE_POOL_TIMEOUT_SECONDS = 600.0
DEFAULT_JUDGE_RETRY_DELAYS_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_GEMINI_THINKING_LEVEL = "minimal"
DEFAULT_GEMINI_THINKING_BUDGET = 0

_judge_client: Any | None = None
_ENV_LOADED = False

_THIS_FILE = Path(__file__).resolve()
_ROOT_DIR = _THIS_FILE.parents[3]
_DEFAULT_ENV_CANDIDATES = (
    _ROOT_DIR / ".env",
    _ROOT_DIR / "PTA" / "search_r1_like" / ".env",
)


class DeepeyesJudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judgement: Literal["CORRECT", "INCORRECT"]


class DeepeyesJudgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = DEFAULT_JUDGE_MODEL
    max_output_tokens: int = Field(default=DEFAULT_MAX_OUTPUT_TOKENS, ge=32, le=16384)
    system_prompt: str
    user_prompt: str


def _deepeyes_verdict_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "judgement": {
                "type": "string",
                "enum": ["CORRECT", "INCORRECT"],
            }
        },
        "required": ["judgement"],
        "propertyOrdering": ["judgement"],
    }


def _extract_parsed_verdict(response: Any) -> DeepeyesJudgeVerdict:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, DeepeyesJudgeVerdict):
        return parsed
    if parsed is not None:
        return DeepeyesJudgeVerdict.model_validate(parsed)

    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        cleaned = text.strip()
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if json_match:
            try:
                return DeepeyesJudgeVerdict.model_validate(json.loads(json_match.group(0)))
            except Exception:
                pass
        try:
            return DeepeyesJudgeVerdict.model_validate_json(cleaned)
        except Exception:
            pass

    raise RuntimeError(
        "Deepeyes judge response did not produce a usable structured output. "
        f"text={getattr(response, 'text', None)!r} parsed={getattr(response, 'parsed', None)!r}"
    )


def _strip_optional_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _load_env_file_once() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return

    candidate_env_files: list[Path] = []
    explicit = os.environ.get("DEEPEYES_ENV_FILE") or os.environ.get("SEARCH_R1_ENV_FILE")
    if explicit:
        candidate_env_files.append(Path(explicit).expanduser())
    candidate_env_files.extend(_DEFAULT_ENV_CANDIDATES)

    seen: set[Path] = set()
    for env_path in candidate_env_files:
        if env_path in seen or not env_path.is_file():
            continue
        seen.add(env_path)
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), _strip_optional_quotes(value))

    _ENV_LOADED = True


def _get_judge_client() -> Any:
    global _judge_client

    if _judge_client is None:
        _load_env_file_once()
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not set for Deepeyes judge requests.")

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("Deepeyes Gemini judge requires the `google-genai` package.") from exc

        http_options_kwargs: dict[str, Any] = {
            "client_args": {
                "timeout": httpx.Timeout(
                    connect=DEFAULT_JUDGE_CONNECT_TIMEOUT_SECONDS,
                    read=DEFAULT_JUDGE_READ_TIMEOUT_SECONDS,
                    write=DEFAULT_JUDGE_WRITE_TIMEOUT_SECONDS,
                    pool=DEFAULT_JUDGE_POOL_TIMEOUT_SECONDS,
                )
            }
        }
        base_url = os.environ.get("GEMINI_BASE_URL")
        if base_url:
            http_options_kwargs["base_url"] = base_url

        _judge_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(**http_options_kwargs),
        )

    return _judge_client


def _is_retryable_judge_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in {408, 429, 500, 502, 503, 504}:
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in {408, 429, 500, 502, 503, 504}:
        return True
    return False


def _build_gemini_thinking_config(*, model: str, types_module):
    normalized = model.strip().lower()
    if normalized.startswith("gemini-2.5"):
        return types_module.ThinkingConfig(thinking_budget=DEFAULT_GEMINI_THINKING_BUDGET)
    return types_module.ThinkingConfig(thinking_level=DEFAULT_GEMINI_THINKING_LEVEL)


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
    try:
        from google.genai import types
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Deepeyes Gemini judge requires the `google-genai` package.") from exc

    config = types.GenerateContentConfig(
        system_instruction=request.system_prompt,
        response_mime_type="application/json",
        response_json_schema=_deepeyes_verdict_schema(),
        max_output_tokens=request.max_output_tokens,
        thinking_config=_build_gemini_thinking_config(model=request.model, types_module=types),
    )

    last_exc: Exception | None = None
    total_attempts = len(DEFAULT_JUDGE_RETRY_DELAYS_SECONDS) + 1
    for attempt in range(total_attempts):
        try:
            response = client.models.generate_content(
                model=request.model,
                contents=request.user_prompt,
                config=config,
            )
            verdict = _extract_parsed_verdict(response)
            logger.debug("Deepeyes judge judgement=%s", verdict.judgement)
            return verdict
        except Exception as exc:
            if not _is_retryable_judge_error(exc) or attempt >= len(DEFAULT_JUDGE_RETRY_DELAYS_SECONDS):
                raise
            last_exc = exc
            delay = DEFAULT_JUDGE_RETRY_DELAYS_SECONDS[attempt]
            logger.warning(
                "Deepeyes judge request failed with %s on attempt %d/%d; retrying in %.1fs",
                type(exc).__name__,
                attempt + 1,
                total_attempts,
                delay,
            )
            time.sleep(delay)

    if last_exc is not None:  # pragma: no cover - defensive; loop returns or raises above
        raise last_exc
    raise RuntimeError("Deepeyes judge retry loop exited unexpectedly.")
