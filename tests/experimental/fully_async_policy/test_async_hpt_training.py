from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.fully_async_policy.detach_utils import RolloutSample
from verl.experimental.fully_async_policy.hpt_gate import HptRouteMetadata
from verl.experimental.fully_async_policy.hpt_payload import HptSftPayload
from verl.experimental.fully_async_policy.hpt_training import filter_hpt_stale_rollout_samples
from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer
from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch


def _hpt_training_config():
    return OmegaConf.create(
        {
            "async_hpt": {
                "enabled": True,
                "rl_old_logprob_source": "rollout",
                "k_max": None,
            },
            "algorithm": {
                "rollout_correction": {
                    "bypass_mode": False,
                    "rollout_is": None,
                    "rollout_rs": None,
                },
            },
            "actor_rollout_ref": {
                "actor": {
                    "loss_agg_mode": "token-mean",
                    "loss_scale_factor": None,
                    "policy_loss": {"loss_mode": "vanilla"},
                },
            },
        }
    )


def _hpt_logprob_batch() -> DataProto:
    response_mask = torch.ones(2, 3, dtype=torch.long)
    return DataProto.from_dict(
        tensors={
            "response_mask": response_mask,
            "rollout_log_probs": torch.tensor(
                [
                    [-0.1, -0.2, -0.3],
                    [0.0, 0.0, 0.0],
                ],
                dtype=torch.float32,
            ),
            "hpt_is_sft": torch.tensor([False, True]),
            "hpt_seq_weight": torch.tensor([0.25, 1.0], dtype=torch.float32),
            "hpt_length_divisor": torch.tensor([3.0, 3.0], dtype=torch.float32),
            "hpt_loss_denominator": torch.tensor([1.25, 1.25], dtype=torch.float32),
        },
        non_tensors={
            "uid": np.array(["uid_rl", "sft_uid"], dtype=object),
        },
    )


def test_hpt_fit_compute_log_prob_uses_rollout_logprobs_without_old_policy_forward():
    trainer = object.__new__(SeparateRayPPOTrainer)
    trainer.config = _hpt_training_config()
    trainer.metrics = {}
    trainer.timing_raw = {}

    def _unexpected_old_log_prob(_batch):
        raise AssertionError("HPT v1 should use rollout_log_probs as old_log_probs")

    trainer._compute_old_log_prob = _unexpected_old_log_prob
    batch = _hpt_logprob_batch()

    result = SeparateRayPPOTrainer._fit_compute_log_prob(trainer, batch)

    torch.testing.assert_close(result.batch["old_log_probs"], batch.batch["rollout_log_probs"])
    assert "actor/entropy" not in trainer.metrics


def test_hpt_rollout_correction_excludes_sft_rows_from_rejection_and_weights():
    response_mask = torch.ones(2, 3, dtype=torch.float32)
    batch = DataProto.from_dict(
        tensors={
            "old_log_probs": torch.full((2, 3), 10.0, dtype=torch.float32),
            "rollout_log_probs": torch.zeros(2, 3, dtype=torch.float32),
            "response_mask": response_mask.clone(),
            "hpt_is_sft": torch.tensor([False, True]),
        }
    )
    config = RolloutCorrectionConfig(
        rollout_is="token",
        rollout_is_threshold=2.0,
        rollout_rs="token_k2",
        rollout_rs_threshold=0.1,
    )

    corrected, metrics = compute_rollout_correction_and_add_to_batch(batch, config)

    torch.testing.assert_close(corrected.batch["response_mask"][0], torch.zeros(3))
    torch.testing.assert_close(corrected.batch["response_mask"][1], torch.ones(3))
    torch.testing.assert_close(corrected.batch["rollout_is_weights"][1], torch.ones(3))
    assert metrics["rollout_corr/hpt_sft_excluded_rows"] == pytest.approx(1.0)


def _route(*, is_sft: bool, prompt_uid: str, group_uid: str) -> HptRouteMetadata:
    return HptRouteMetadata(
        is_sft=is_sft,
        prompt_uid=prompt_uid,
        group_uid=group_uid,
        missing_tau=False,
        success_probability=0.0 if is_sft else 1.0,
        success_count=0 if is_sft else 4,
        total_count=1 if is_sft else 4,
        gamma=0.0,
        success_threshold=0.0,
        success_score_key="success",
    )


def _rl_sample_with_generation_step(*, sample_id: str, prompt_uid: str, group_uid: str, max_step: int):
    batch = _hpt_logprob_batch()
    batch.non_tensor_batch["uid"] = np.array([group_uid, group_uid], dtype=object)
    batch.non_tensor_batch["prompt_uid"] = np.array([prompt_uid, prompt_uid], dtype=object)
    batch.non_tensor_batch["min_global_steps"] = np.array([max_step, max_step], dtype=object)
    batch.non_tensor_batch["max_global_steps"] = np.array([max_step, max_step], dtype=object)
    return RolloutSample(
        full_batch=batch,
        sample_id=sample_id,
        epoch=0,
        rollout_status={},
        hpt_route=_route(is_sft=False, prompt_uid=prompt_uid, group_uid=group_uid),
    )


def test_hpt_staleness_filter_drops_only_stale_rl_samples_and_keeps_sft_samples():
    config = _hpt_training_config()
    config.async_hpt.k_max = 2
    stale_rl = _rl_sample_with_generation_step(
        sample_id="stale",
        prompt_uid="p-stale",
        group_uid="uid_stale",
        max_step=3,
    )
    fresh_rl = _rl_sample_with_generation_step(
        sample_id="fresh",
        prompt_uid="p-fresh",
        group_uid="uid_fresh",
        max_step=9,
    )
    sft = RolloutSample(
        full_batch=HptSftPayload(
            prompt_uid="p-sft",
            messages=[
                {"role": "system", "content": "S"},
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "A"},
            ],
        ),
        sample_id="sft",
        epoch=0,
        rollout_status={},
        hpt_route=_route(is_sft=True, prompt_uid="p-sft", group_uid="uid_sft"),
    )

    kept, metrics = filter_hpt_stale_rollout_samples(
        [stale_rl, fresh_rl, sft],
        config=config,
        current_param_version=10,
    )

    assert [sample.sample_id for sample in kept] == ["fresh", "sft"]
    assert metrics["hpt/rl_stale_dropped"] == 1
    assert metrics["hpt/sft_staleness_exempt"] == 1
