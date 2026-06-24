from __future__ import annotations

import pytest
import ray
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the HPT Ray/GPU smoke test.")
def test_hpt_loss_runs_backward_inside_ray_gpu_actor():
    started_ray = False
    if not ray.is_initialized():
        ray.init(num_cpus=2, num_gpus=1, include_dashboard=False, ignore_reinit_error=True)
        started_ray = True

    @ray.remote(num_gpus=0.01)
    class _HptGpuActor:
        def run(self):
            import torch

            from verl import DataProto
            from verl.utils import tensordict_utils as tu
            from verl.workers.config.actor import ActorConfig, PolicyLossConfig
            from verl.workers.utils.losses import ppo_loss

            device = torch.device("cuda:0")
            response_log_probs = torch.tensor(
                [[-0.5, -0.5], [-1.0, -1.0]],
                dtype=torch.float32,
                device=device,
                requires_grad=True,
            )
            data = DataProto.from_dict(
                tensors={
                    "prompts": torch.ones(2, 1, dtype=torch.long, device=device),
                    "responses": torch.ones(2, 2, dtype=torch.long, device=device),
                    "attention_mask": torch.ones(2, 3, dtype=torch.long, device=device),
                    "response_mask": torch.ones(2, 2, dtype=torch.long, device=device),
                    "old_log_probs": torch.tensor(
                        [[-0.5, -0.5], [-100.0, -100.0]],
                        dtype=torch.float32,
                        device=device,
                    ),
                    "advantages": torch.tensor(
                        [[2.0, 2.0], [1.0, 1.0]],
                        dtype=torch.float32,
                        device=device,
                    ),
                    "hpt_is_sft": torch.tensor([False, True], device=device),
                    "hpt_seq_weight": torch.tensor([0.25, 1.0], dtype=torch.float32, device=device),
                    "hpt_length_divisor": torch.tensor([2.0, 2.0], dtype=torch.float32, device=device),
                    "hpt_loss_denominator": torch.tensor([1.25, 1.25], dtype=torch.float32, device=device),
                }
            ).to_tensordict()
            tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None, global_batch_size=None)

            model_output = {
                "log_probs": torch.cat(
                    [
                        response_log_probs,
                        torch.zeros(2, 1, dtype=torch.float32, device=device),
                    ],
                    dim=-1,
                ).reshape(-1)
            }
            config = ActorConfig(
                strategy="fsdp",
                rollout_n=1,
                ppo_micro_batch_size=1,
                clip_ratio=0.2,
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                policy_loss=PolicyLossConfig(loss_mode="vanilla"),
                entropy_coeff=0.0,
                use_kl_loss=False,
            )
            loss, metrics = ppo_loss(config, model_output, data)
            loss.backward()
            torch.cuda.synchronize(device)
            return {
                "loss": float(loss.detach().cpu()),
                "grad": response_log_probs.grad.detach().cpu().tolist(),
                "sft_nll": float(metrics["hpt/sft_nll"].aggregate()),
                "device": torch.cuda.get_device_name(0),
            }

    try:
        actor = _HptGpuActor.remote()
        result = ray.get(actor.run.remote())
    finally:
        if started_ray:
            ray.shutdown()

    assert result["loss"] == pytest.approx(-1.2)
    assert result["grad"][0] == pytest.approx([-0.2, -0.2])
    assert result["grad"][1] == pytest.approx([-0.4, -0.4])
    assert result["sft_nll"] == pytest.approx(1.0)
    assert result["device"]
