from __future__ import annotations

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.experimental.fully_async_policy.fully_async_trainer import FullyAsyncTrainer
from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer

_TrainerImpl = FullyAsyncTrainer.__ray_actor_class__


def _trainer_for_metric_collection():
    trainer = object.__new__(_TrainerImpl)
    trainer.current_param_version = 8
    trainer.stale_trajectory_processed = 0
    return trainer


def _hpt_monitoring_batch() -> DataProto:
    return DataProto.from_dict(
        tensors={
            "hpt_is_sft": torch.tensor([True, False, False, False, False, False], dtype=torch.bool),
            "hpt_seq_weight": torch.tensor([1.0, 0.5, 0.5, 0.5, 0.5, 1.0], dtype=torch.float32),
        },
        non_tensors={
            "hpt_group_uid": np.array(
                [
                    "uid-zero-sft",
                    "uid-fractional-rl",
                    "uid-fractional-rl",
                    "uid-one-rl",
                    "uid-one-rl",
                    "uid-missing-tau-fallback",
                ],
                dtype=object,
            ),
            "hpt_route_is_sft": np.array([True, False, False, False, False, False], dtype=object),
            "hpt_missing_tau": np.array([False, False, False, False, False, True], dtype=object),
            "hpt_success_probability": np.array([0.0, 0.5, 0.5, 1.0, 1.0, 0.0], dtype=object),
        },
        meta_info={
            "trajectory_param_versions": [8, 8, 8, 8, 8, 8],
            "hpt/rl_stale_dropped": 2,
        },
    )


def test_fully_async_trainer_collects_hpt_monitoring_metrics_at_prompt_group_grain():
    trainer = _trainer_for_metric_collection()
    metrics = {}

    _TrainerImpl._collect_metrics_from_samples(trainer, _hpt_monitoring_batch(), metrics)

    assert metrics["hpt/num_sft"] == pytest.approx(1.0)
    assert metrics["hpt/num_rl_groups"] == pytest.approx(3.0)
    assert metrics["hpt/missing_tau_count"] == pytest.approx(1.0)
    assert metrics["hpt/offline_data_ratio"] == pytest.approx(1 / 4)
    assert metrics["hpt/p_success_zero_ratio"] == pytest.approx(2 / 4)
    assert metrics["hpt/rl_stale_dropped"] == pytest.approx(2.0)


def test_hpt_monitoring_fails_closed_when_route_metadata_is_missing():
    trainer = _trainer_for_metric_collection()
    batch = DataProto.from_dict(
        tensors={"hpt_is_sft": torch.tensor([True], dtype=torch.bool)},
        meta_info={"trajectory_param_versions": [8]},
    )

    with pytest.raises(ValueError, match="hpt_group_uid"):
        _TrainerImpl._collect_metrics_from_samples(trainer, batch, {})


def test_hpt_monitoring_ignores_neutral_padding_rows():
    trainer = _trainer_for_metric_collection()
    batch = DataProto.from_dict(
        tensors={
            "hpt_is_sft": torch.tensor([True, False], dtype=torch.bool),
            "hpt_seq_weight": torch.tensor([1.0, 0.0], dtype=torch.float32),
        },
        non_tensors={
            "hpt_group_uid": np.array(["uid-sft", "uid-sft"], dtype=object),
            "hpt_route_is_sft": np.array([True, True], dtype=object),
            "hpt_missing_tau": np.array([False, False], dtype=object),
            "hpt_success_probability": np.array([0.0, 0.0], dtype=object),
        },
        meta_info={"trajectory_param_versions": [8, 8]},
    )
    metrics = {}

    _TrainerImpl._collect_metrics_from_samples(trainer, batch, metrics)

    assert metrics["hpt/num_sft"] == pytest.approx(1.0)
    assert metrics["hpt/num_rl_groups"] == pytest.approx(0.0)
    assert metrics["hpt/offline_data_ratio"] == pytest.approx(1.0)


def test_hpt_score_sum_uses_rl_group_scores_and_ignores_sft_pseudo_reward():
    reward_tensor = torch.zeros(3, 4, dtype=torch.float32)
    reward_tensor[0, -1] = 1.0  # SFT beta pseudo reward; must not affect score/sum.
    reward_tensor[1, -1] = 1.0

    batch = DataProto.from_dict(
        tensors={
            "hpt_is_sft": torch.tensor([True, False, False], dtype=torch.bool),
            "hpt_seq_weight": torch.tensor([1.0, 0.5, 0.5], dtype=torch.float32),
        },
        non_tensors={
            "hpt_group_uid": np.array(["uid-sft", "uid-rl", "uid-rl"], dtype=object),
            "hpt_route_is_sft": np.array([True, False, False], dtype=object),
            "hpt_missing_tau": np.array([False, False, False], dtype=object),
            "hpt_success_probability": np.array([0.0, 0.5, 0.5], dtype=object),
        },
    )

    metrics = SeparateRayPPOTrainer._compute_reward_breakdown_metrics(
        reward_tensor,
        reward_extra_infos_dict=None,
        batch=batch,
    )

    assert reward_tensor.sum(dim=-1).mean().item() == pytest.approx(2.0 / 3.0)
    assert metrics["score/sum"] == pytest.approx(0.25)
