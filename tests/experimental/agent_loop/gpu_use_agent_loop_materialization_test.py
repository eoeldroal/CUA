from __future__ import annotations

import numpy as np
import pytest
import ray
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for GPU materialization regression tests.",
)


@ray.remote(num_gpus=0.01)
class _GpuAgentLoopMaterializationActor:
    def run(self) -> dict:
        from verl.experimental.agent_loop.agent_loop import (
            AgentLoopMetrics,
            AgentLoopWorker,
            _InternalAgentLoopOutput,
        )

        device = torch.device("cuda:0")
        worker = object.__new__(AgentLoopWorker)
        worker.reward_loop_worker_handles = None
        worker.rollout_config = {"calculate_log_probs": True}

        prompt_width = 3
        response_width = 4

        def make_output(row: int, *, has_generation: bool) -> _InternalAgentLoopOutput:
            prompt_ids = torch.tensor([[101, 102, 1000 + row]], dtype=torch.long, device=device)
            if has_generation:
                response_ids = torch.tensor(
                    [[10 + row, 20 + row, 30 + row, 40 + row]],
                    dtype=torch.long,
                    device=device,
                )
                response_mask = torch.ones((1, response_width), dtype=torch.long, device=device)
                response_logprobs = torch.full(
                    (1, response_width),
                    fill_value=-float(row + 1) / 10.0,
                    dtype=torch.float32,
                    device=device,
                )
                response_attention = torch.ones((1, response_width), dtype=torch.long, device=device)
            else:
                response_ids = torch.zeros((1, response_width), dtype=torch.long, device=device)
                response_mask = torch.zeros((1, response_width), dtype=torch.long, device=device)
                response_logprobs = None
                response_attention = torch.zeros((1, response_width), dtype=torch.long, device=device)

            input_ids = torch.cat([prompt_ids, response_ids], dim=1)
            attention_mask = torch.cat(
                [torch.ones((1, prompt_width), dtype=torch.long, device=device), response_attention],
                dim=1,
            )
            position_ids = torch.arange(prompt_width + response_width, dtype=torch.long, device=device).unsqueeze(0)

            return _InternalAgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_mask=response_mask,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                response_logprobs=response_logprobs,
                reward_score=None,
                num_turns=1,
                metrics=AgentLoopMetrics(num_preempted=0 if has_generation else 1),
                extra_fields={"generation_stop_reason": "stop" if has_generation else "abort"},
            )

        def make_non_tensor_batch(rows: int) -> dict[str, np.ndarray]:
            return {
                "uid": np.array(["uid_sample_0_32"] * rows, dtype=object),
                "index": np.array([32] * rows, dtype=object),
                "input_pos": np.array(list(range(rows)), dtype=object),
                "extra_info": np.array(
                    [{"source": "gpu-materialization-regression"} for _ in range(rows)],
                    dtype=object,
                ),
            }

        def run_mixed_case(generated_rows: set[int]) -> dict:
            row_count = 8
            outputs = [make_output(row, has_generation=row in generated_rows) for row in range(row_count)]
            batch = worker._postprocess(outputs, make_non_tensor_batch(row_count), validate=False)
            batch.check_consistency()

            assert batch.batch["responses"].device.type == "cuda"
            assert batch.batch["response_mask"].device.type == "cuda"
            assert "rollout_log_probs" in batch.batch.keys()
            rollout_log_probs = batch.batch["rollout_log_probs"]
            assert rollout_log_probs.device.type == "cuda"
            assert tuple(rollout_log_probs.shape) == (row_count, response_width)

            for row in range(row_count):
                if row in generated_rows:
                    expected = torch.full(
                        (response_width,),
                        fill_value=-float(row + 1) / 10.0,
                        dtype=torch.float32,
                        device=device,
                    )
                    torch.testing.assert_close(rollout_log_probs[row], expected)
                    assert int(batch.batch["response_mask"][row].sum().item()) == response_width
                else:
                    assert int(torch.count_nonzero(rollout_log_probs[row]).item()) == 0
                    assert int(batch.batch["response_mask"][row].sum().item()) == 0
                    assert int(batch.batch["attention_mask"][row, prompt_width:].sum().item()) == 0

            assert batch.non_tensor_batch["uid"].tolist() == ["uid_sample_0_32"] * row_count
            assert batch.non_tensor_batch["index"].tolist() == [32] * row_count
            assert batch.non_tensor_batch["input_pos"].tolist() == list(range(row_count))
            assert batch.non_tensor_batch["generation_stop_reason"].tolist() == [
                "stop" if row in generated_rows else "abort" for row in range(row_count)
            ]

            return {
                "rows": row_count,
                "generated_rows": sorted(generated_rows),
                "zero_logprob_rows": [
                    row for row in range(row_count) if int(torch.count_nonzero(rollout_log_probs[row]).item()) == 0
                ],
            }

        def run_all_abort_case() -> dict:
            row_count = 4
            outputs = [make_output(row, has_generation=False) for row in range(row_count)]
            batch = worker._postprocess(outputs, make_non_tensor_batch(row_count), validate=False)
            batch.check_consistency()

            assert batch.batch["responses"].device.type == "cuda"
            assert "rollout_log_probs" in batch.batch.keys()
            assert batch.batch["rollout_log_probs"].device.type == "cuda"
            assert int(torch.count_nonzero(batch.batch["rollout_log_probs"]).item()) == 0
            assert int(batch.batch["response_mask"].sum().item()) == 0
            assert int(batch.batch["attention_mask"][:, prompt_width:].sum().item()) == 0
            assert batch.non_tensor_batch["generation_stop_reason"].tolist() == ["abort"] * row_count

            return {"rows": row_count}

        def run_missing_generated_logprob_case() -> dict:
            outputs = [make_output(0, has_generation=True), make_output(1, has_generation=False)]
            outputs[0].response_logprobs = None

            try:
                worker._postprocess(outputs, make_non_tensor_batch(len(outputs)), validate=False)
            except ValueError as exc:
                message = str(exc)
                assert "calculate_log_probs=True" in message
                assert "response_logprobs" in message
                assert "[0]" in message
                return {"message": message}

            raise AssertionError("generated response rows without response_logprobs must fail closed")

        torch.cuda.synchronize(device)
        return {
            "device": torch.cuda.get_device_name(0),
            "normal_first": run_mixed_case({0, 2, 5}),
            "abort_first": run_mixed_case({2, 4, 7}),
            "all_abort": run_all_abort_case(),
            "missing_generated_logprobs": run_missing_generated_logprob_case(),
        }


def test_gpu_use_agent_loop_materialization_handles_abort_rows_on_cuda():
    if not ray.is_initialized():
        ray.init(num_cpus=2, num_gpus=1, include_dashboard=False, ignore_reinit_error=True)

    actor = _GpuAgentLoopMaterializationActor.remote()
    result = ray.get(actor.run.remote())

    assert result["device"]
    assert result["normal_first"] == {
        "rows": 8,
        "generated_rows": [0, 2, 5],
        "zero_logprob_rows": [1, 3, 4, 6, 7],
    }
    assert result["abort_first"] == {
        "rows": 8,
        "generated_rows": [2, 4, 7],
        "zero_logprob_rows": [0, 1, 3, 5, 6],
    }
    assert result["all_abort"] == {"rows": 4}
    assert "calculate_log_probs=True" in result["missing_generated_logprobs"]["message"]
