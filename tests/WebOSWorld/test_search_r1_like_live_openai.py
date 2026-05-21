from __future__ import annotations

import os
from pathlib import Path

import pytest

from WebOSWorld.search_r1_like import reward_fn_search_r1 as reward_mod


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = ROOT / "WebOSWorld" / "search_r1_like" / ".env"


def _has_openai_key(env_file: Path | None) -> bool:
    if os.environ.get("OPENAI_API_KEY"):
        return True
    if env_file and env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or not line.startswith("OPENAI_API_KEY="):
                continue
            _, value = line.split("=", 1)
            if value.strip().strip("'\""):
                return True
    return False


def _resolve_env_file() -> Path | None:
    candidate = os.environ.get("SEARCH_R1_ENV_FILE")
    if candidate:
        return Path(candidate).expanduser()
    return DEFAULT_ENV_FILE


@pytest.fixture(autouse=True)
def _reset_reward_singletons():
    reward_mod._ENV_LOADED = False
    reward_mod._ASYNC_OPENAI_CLIENT = None


@pytest.mark.asyncio
async def test_search_r1_llm_judge_live_smoke_with_gpt_54_mini():
    env_file = _resolve_env_file()
    if not _has_openai_key(env_file):
        pytest.skip("OPENAI_API_KEY is not configured in the current shell or Search-R1 .env")

    assert reward_mod._DEFAULT_JUDGE_MODEL == "gpt-5.4-mini"

    correct_score = await reward_mod.compute_score(
        data_source="searchR1_live",
        solution_str="<answer>Paris</answer>",
        ground_truth={"target": ["Paris"]},
        extra_info={"question": "What is the capital of France?"},
        scoring_mode="llm_judge",
        dotenv_path=str(env_file) if env_file else None,
        llm_judge_timeout_seconds=30.0,
    )
    wrong_score = await reward_mod.compute_score(
        data_source="searchR1_live",
        solution_str="<answer>Lyon</answer>",
        ground_truth={"target": ["Paris"]},
        extra_info={"question": "What is the capital of France?"},
        scoring_mode="llm_judge",
        dotenv_path=str(env_file) if env_file else None,
        llm_judge_timeout_seconds=30.0,
    )

    assert correct_score == 1.0
    assert wrong_score == 0.0
