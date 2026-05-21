import logging
import os
import time
from typing import Any, Sequence

import numpy as np

from verl.utils.reward_score.math_verify import compute_score as _compute_score_math_verify

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_REWARD_DEBUG = os.getenv("VERL_REWARD_DEBUG", "0") == "1"
_REWARD_DEBUG_SLOW_MS = float(os.getenv("VERL_REWARD_DEBUG_SLOW_MS", "200"))
_REWARD_DEBUG_PREVIEW_CHARS = int(os.getenv("VERL_REWARD_DEBUG_PREVIEW_CHARS", "160"))


def _preview_text(text: str) -> str:
    preview = text.replace("\n", " ")
    if len(preview) <= _REWARD_DEBUG_PREVIEW_CHARS:
        return preview
    return preview[:_REWARD_DEBUG_PREVIEW_CHARS] + "..."


def compute_score_math_verify(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
):
    start_time = time.perf_counter()
    score = None
    try:
        score = _compute_score_math_verify(
            model_output=solution_str,
            ground_truth=ground_truth,
        )
        return score
    finally:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        if _REWARD_DEBUG or elapsed_ms >= _REWARD_DEBUG_SLOW_MS:
            extra_info_dict = extra_info if isinstance(extra_info, dict) else {}
            logger.warning(
                "REWARD DEBUG wrapper total_ms=%.2f data_source=%s num_turns=%s output_chars=%s "
                "has_boxed=%s has_tool=%s gt=%s score=%s preview=%s",
                elapsed_ms,
                data_source,
                extra_info_dict.get("num_turns"),
                len(solution_str),
                "\\boxed{" in solution_str,
                "<tool_call>" in solution_str or "<tool_response>" in solution_str,
                ground_truth,
                score,
                _preview_text(solution_str),
            )


def merge_webgym_reward_extra_info(
    base: dict[str, Any] | None,
    patch: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge reward extra-info rows using the same shallow semantics as the reward-loop fallback."""
    merged: dict[str, Any] = {}
    if isinstance(base, dict):
        merged.update(base)
    if isinstance(patch, dict):
        merged.update(patch)
    return merged


def pack_webgym_reward_extra_infos(
    reward_extra_infos: Sequence[dict[str, Any] | None],
    *,
    template_non_tensor_batch: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Pack reward extra-info rows into non-tensor batch columns.

    This mirrors the generic fallback path in RewardLoopManager so the math reward module
    can participate in the same reward-loop protocol without introducing a WebGym schema.
    """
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
