from __future__ import annotations

import pytest
import torch

from verl import DataProto
from verl.utils import tensordict_utils as tu
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.utils.losses import ppo_loss


def _actor_config(*, loss_mode: str = "vanilla") -> ActorConfig:
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        policy_loss=PolicyLossConfig(loss_mode=loss_mode),
        entropy_coeff=0.0,
        use_kl_loss=False,
    )
    return config


def _loss_tensordict(tensors: dict[str, torch.Tensor]):
    batch_size, response_len = tensors["response_mask"].shape
    tensors = {
        "prompts": torch.ones(batch_size, 1, dtype=torch.long),
        "responses": torch.arange(response_len, dtype=torch.long).unsqueeze(0).repeat(batch_size, 1),
        "attention_mask": torch.ones(batch_size, response_len + 1, dtype=torch.long),
        **tensors,
    }
    batch = DataProto.from_dict(tensors=tensors).to_tensordict()
    tu.assign_non_tensor(batch, dp_size=1, batch_num_tokens=None, global_batch_size=None)
    return batch


def _model_output_from_response_log_probs(response_log_probs: torch.Tensor) -> dict[str, torch.Tensor]:
    trailing_token = torch.zeros(
        response_log_probs.shape[0],
        1,
        dtype=response_log_probs.dtype,
        device=response_log_probs.device,
    )
    return {"log_probs": torch.cat([response_log_probs, trailing_token], dim=-1).reshape(-1)}


def test_hpt_ppo_loss_uses_detached_current_logprob_reference_for_sft_rows():
    log_prob = torch.full((1, 2), -1.0, dtype=torch.float32, requires_grad=True)
    data = _loss_tensordict(
        {
            "response_mask": torch.ones(1, 2, dtype=torch.long),
            "old_log_probs": torch.full((1, 2), -100.0, dtype=torch.float32),
            "advantages": torch.ones(1, 2, dtype=torch.float32),
            "hpt_is_sft": torch.tensor([True]),
            "hpt_seq_weight": torch.tensor([1.0], dtype=torch.float32),
            "hpt_length_divisor": torch.tensor([2.0], dtype=torch.float32),
            "hpt_loss_denominator": torch.tensor([1.0], dtype=torch.float32),
        }
    )

    loss, metrics = ppo_loss(_actor_config(), _model_output_from_response_log_probs(log_prob), data)
    loss.backward()

    torch.testing.assert_close(loss.detach(), torch.tensor(-1.0))
    torch.testing.assert_close(log_prob.grad, torch.full_like(log_prob, -0.5))
    assert metrics["hpt/sft_nll"].aggregate() == pytest.approx(1.0)


def test_hpt_ppo_loss_uses_prompt_equal_sequence_weights_for_mixed_rows():
    log_prob = torch.tensor(
        [
            [-0.5, -0.5],
            [-1.0, -1.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    data = _loss_tensordict(
        {
            "response_mask": torch.ones(2, 2, dtype=torch.long),
            "old_log_probs": torch.tensor(
                [
                    [-0.5, -0.5],
                    [-100.0, -100.0],
                ],
                dtype=torch.float32,
            ),
            "advantages": torch.tensor(
                [
                    [2.0, 2.0],
                    [1.0, 1.0],
                ],
                dtype=torch.float32,
            ),
            "hpt_is_sft": torch.tensor([False, True]),
            "hpt_seq_weight": torch.tensor([0.25, 1.0], dtype=torch.float32),
            "hpt_length_divisor": torch.tensor([2.0, 2.0], dtype=torch.float32),
            "hpt_loss_denominator": torch.tensor([1.25, 1.25], dtype=torch.float32),
        }
    )

    loss, metrics = ppo_loss(_actor_config(), _model_output_from_response_log_probs(log_prob), data)
    loss.backward()

    torch.testing.assert_close(loss.detach(), torch.tensor(-1.2))
    expected_grad = torch.tensor([[-0.2, -0.2], [-0.4, -0.4]], dtype=torch.float32)
    torch.testing.assert_close(log_prob.grad, expected_grad)
    assert metrics["hpt/rl_loss_component"].aggregate() == pytest.approx(-0.4)
    assert metrics["hpt/sft_loss_component"].aggregate() == pytest.approx(-0.8)
    assert metrics["hpt/sft_response_token_count"].aggregate() == pytest.approx(2.0)


def test_hpt_ppo_loss_fails_closed_for_unsupported_base_loss_mode():
    log_prob = torch.zeros((1, 2), dtype=torch.float32)
    data = _loss_tensordict(
        {
            "response_mask": torch.ones(1, 2, dtype=torch.long),
            "old_log_probs": torch.zeros(1, 2, dtype=torch.float32),
            "advantages": torch.ones(1, 2, dtype=torch.float32),
            "hpt_is_sft": torch.tensor([False]),
            "hpt_seq_weight": torch.tensor([1.0], dtype=torch.float32),
            "hpt_length_divisor": torch.tensor([2.0], dtype=torch.float32),
            "hpt_loss_denominator": torch.tensor([1.0], dtype=torch.float32),
        }
    )

    with pytest.raises(ValueError, match="HPT.*vanilla"):
        ppo_loss(_actor_config(loss_mode="gspo"), _model_output_from_response_log_probs(log_prob), data)
