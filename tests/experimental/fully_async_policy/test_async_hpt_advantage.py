from __future__ import annotations

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.ray_trainer import compute_advantage


def _hpt_mixed_reward_batch() -> DataProto:
    response_mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    rewards = torch.zeros_like(response_mask, dtype=torch.float32)
    rewards[0, -1] = 1.0
    rewards[1, -1] = 3.0
    rewards[2, 1] = 0.7

    return DataProto.from_dict(
        tensors={
            "response_mask": response_mask,
            "token_level_rewards": rewards,
            "hpt_is_sft": torch.tensor([False, False, True]),
            "hpt_seq_weight": torch.tensor([0.25, 0.25, 1.0], dtype=torch.float32),
            "hpt_length_divisor": torch.tensor([4.0, 4.0, 2.0], dtype=torch.float32),
            "hpt_loss_denominator": torch.tensor([1.5, 1.5, 1.5], dtype=torch.float32),
        },
        non_tensors={
            "uid": np.array(["uid_rl", "uid_rl", "sft_uid_sft"], dtype=object),
        },
    )


def test_hpt_grpo_advantage_keeps_rl_group_and_overrides_sft_singleton():
    batch = compute_advantage(
        _hpt_mixed_reward_batch(),
        adv_estimator=AdvantageEstimator.GRPO,
        norm_adv_by_std_in_grpo=False,
    )

    expected = torch.tensor(
        [
            [-1.0, -1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.7, 0.7, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(batch.batch["advantages"], expected)
    torch.testing.assert_close(batch.batch["returns"], expected)
