import asyncio

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from tensordict import TensorDict

from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymRemoteError
from verl.experimental.fully_async_policy.detach_utils import RolloutSample, prepare_single_generation_data
from verl.experimental.fully_async_policy.fully_async_rollouter import FullyAsyncRollouter
from verl.experimental.fully_async_policy.hpt_rollout_accumulator import (
    HptPromptGroupAccumulator,
    HptTrajectoryAttemptResult,
)
from verl.protocol import DataProto

_RollouterImpl = FullyAsyncRollouter.__ray_actor_class__


class _FakeMessageQueueClient:
    def __init__(self):
        self.samples = []

    async def put_sample(self, sample):
        self.samples.append(sample)
        return True

    async def get_statistics(self):
        return {"queue_size": len(self.samples)}

    async def get_queue_size(self):
        return len(self.samples)


class _FakeGeneratedAttemptManager:
    def __init__(self, *, fail_index: int | None = None, abort_index: int | None = None):
        self.calls = []
        self.fail_index = fail_index
        self.abort_index = abort_index

    async def generate_sequences_single(self, full_batch):
        assert len(full_batch) == 1
        rollout_index = int(full_batch.non_tensor_batch["hpt_rollout_index"][0])
        self.calls.append(full_batch)
        if self.fail_index is not None and rollout_index == self.fail_index:
            raise WebOsGymRemoteError(
                op="reward",
                session_id=1807972803,
                task_id="task-hpt-scheduler",
                error_type="TIMEOUT",
                message="Deadline exceeded in observe",
            )
        if self.abort_index is not None and rollout_index == self.abort_index:
            batch = _generated_attempt_batch(rollout_index)
            batch.non_tensor_batch["infra_abort"] = np.array([True], dtype=object)
            batch.non_tensor_batch["infra_abort_details"] = np.array(
                [{"server_id": "student-replica-0", "image_count": 17}],
                dtype=object,
            )
            return batch
        return _generated_attempt_batch(rollout_index)


class _FakeHptGate:
    def __init__(self):
        self.calls = []

    def route_rollout_sample(self, *args, **kwargs):
        self.calls.append((args, kwargs))

    def statistics(self):
        return {"hpt/num_sft_routed": 0, "hpt/num_rl_routed": len(self.calls), "hpt/missing_tau_count": 0}


def _generated_attempt_batch(rollout_index: int) -> DataProto:
    batch = TensorDict(
        {
            "prompts": torch.full((1, 4), rollout_index + 1, dtype=torch.long),
            "responses": torch.full((1, 8), rollout_index + 11, dtype=torch.long),
            "response_mask": torch.ones(1, 8, dtype=torch.long),
            "input_ids": torch.full((1, 12), rollout_index + 21, dtype=torch.long),
            "attention_mask": torch.ones(1, 12, dtype=torch.long),
            "position_ids": torch.arange(12, dtype=torch.long).unsqueeze(0),
            "rollout_log_probs": torch.zeros(1, 8, dtype=torch.float32),
            "rm_scores": torch.full((1, 8), float(rollout_index), dtype=torch.float32),
        },
        batch_size=1,
    )
    return DataProto(
        batch=batch,
        non_tensor_batch={
            "uid": np.array([f"attempt-{rollout_index}"], dtype=object),
            "hpt_rollout_index": np.array([rollout_index], dtype=object),
            "success": np.array([float(rollout_index)], dtype=object),
        },
        meta_info={
            "metrics": [
                {
                    "generate_sequences": float(rollout_index + 1),
                    "tool_calls": float(rollout_index) / 10.0,
                    "num_preempted": 0,
                }
            ]
        },
    )


def _hpt_scheduler_source_sample(*, rollout_n: int = 3) -> RolloutSample:
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "n": rollout_n,
                    "multi_turn": {"enable": True},
                }
            }
        }
    )
    full_batch = prepare_single_generation_data(
        {
            "raw_prompt": np.array([[{"role": "user", "content": "task"}]], dtype=object),
            "agent_name": np.array(["web_tool_agent"], dtype=object),
            "uid": np.array(["source-uid"], dtype=object),
            "prompt_uid": np.array(["prompt-hpt"], dtype=object),
            "index": np.array([7], dtype=object),
            "task_id": np.array(["task-hpt-scheduler"], dtype=object),
        },
        config,
    )
    full_batch.meta_info["global_steps"] = 12
    full_batch.meta_info["validate"] = False
    return RolloutSample(
        full_batch=full_batch,
        sample_id="sample_hpt_scheduler",
        epoch=0,
        rollout_status={},
    )


async def _drain_active_tasks(rollouter):
    while rollouter.active_tasks:
        await rollouter._wait_for_one_active_task()


def _make_hpt_scheduler_rollouter(*, fail_index: int | None = None, abort_index: int | None = None):
    rollouter = object.__new__(_RollouterImpl)
    rollouter.config = OmegaConf.create(
        {
            "async_hpt": {"enabled": True, "trajectory_scheduler": {"enabled": True}},
            "actor_rollout_ref": {"rollout": {"n": 3}},
        }
    )
    rollouter.async_rollout_manager = _FakeGeneratedAttemptManager(fail_index=fail_index, abort_index=abort_index)
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.hpt_rollout_gate = _FakeHptGate()
    rollouter.hpt_rollout_accumulator = HptPromptGroupAccumulator(rollout_n=3)
    rollouter.hpt_scheduler_groups = {}
    rollouter.hpt_closed_group_uids = set()
    rollouter.lock = asyncio.Lock()
    rollouter.paused = False
    rollouter._resume_event = asyncio.Event()
    rollouter._resume_event.set()
    rollouter.active_tasks = set()
    rollouter.pending_queue = asyncio.Queue()
    rollouter.max_completed_samples = 10
    rollouter.max_required_samples = 10
    rollouter.required_samples = 1
    rollouter.staleness_threshold = 1.0
    rollouter.completed_samples = 0
    rollouter.staleness_samples = 0
    rollouter.max_queue_size = 10
    rollouter.max_concurrent_samples = 1
    rollouter.max_concurrent_trajectory_attempts = 3
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    return rollouter


@pytest.mark.asyncio
async def test_hpt_trajectory_scheduler_routes_group_only_after_all_attempts_complete():
    rollouter = _make_hpt_scheduler_rollouter()
    sample = _hpt_scheduler_source_sample(rollout_n=3)

    await rollouter._submit_hpt_trajectory_attempts(sample)
    assert len(rollouter.active_tasks) == 3
    assert rollouter.hpt_rollout_gate.calls == []
    assert rollouter.message_queue_client.samples == []

    await _drain_active_tasks(rollouter)

    assert [int(call.non_tensor_batch["hpt_rollout_index"][0]) for call in rollouter.async_rollout_manager.calls] == [
        0,
        1,
        2,
    ]
    assert len(rollouter.hpt_rollout_gate.calls) == 1
    args, kwargs = rollouter.hpt_rollout_gate.calls[0]
    assert args[0] is sample
    assert kwargs["source_batch"] is sample.full_batch
    assert kwargs["group_uid"] == "uid_sample_hpt_scheduler"
    generated_batch = kwargs["generated_batch"]
    assert isinstance(generated_batch, DataProto)
    assert generated_batch.non_tensor_batch["hpt_rollout_index"].tolist() == [0, 1, 2]
    assert len(rollouter.message_queue_client.samples) == 1
    assert rollouter.completed_samples == 1
    assert rollouter.total_generated_samples == 1
    assert rollouter.processed_sample_count == 1


@pytest.mark.asyncio
async def test_hpt_trajectory_scheduler_drops_entire_group_when_one_attempt_has_infra_failure(capsys):
    rollouter = _make_hpt_scheduler_rollouter(fail_index=1)
    sample = _hpt_scheduler_source_sample(rollout_n=3)

    await rollouter._submit_hpt_trajectory_attempts(sample)
    await _drain_active_tasks(rollouter)

    captured = capsys.readouterr()
    assert "Dropped HPT trajectory-scheduler group" in captured.out
    assert "sample_hpt_scheduler" in captured.out
    assert "web_osgym_infra_failure" in captured.out
    assert rollouter.hpt_rollout_gate.calls == []
    assert rollouter.message_queue_client.samples == []
    assert rollouter.timeout_dropped_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.total_generated_samples == 0


@pytest.mark.asyncio
async def test_hpt_trajectory_scheduler_drops_infra_abort_without_timeout_metric(capsys):
    rollouter = _make_hpt_scheduler_rollouter(abort_index=1)
    sample = _hpt_scheduler_source_sample(rollout_n=3)

    await rollouter._submit_hpt_trajectory_attempts(sample)
    await _drain_active_tasks(rollouter)

    captured = capsys.readouterr()
    assert "Dropped HPT trajectory-scheduler group" in captured.out
    assert "infra_abort" in captured.out
    assert rollouter.hpt_rollout_gate.calls == []
    assert rollouter.message_queue_client.samples == []
    assert rollouter.timeout_dropped_samples == 0
    assert rollouter.processed_sample_count == 1
    assert rollouter.total_generated_samples == 0


@pytest.mark.asyncio
async def test_processor_worker_uses_hpt_trajectory_scheduler_for_pending_samples():
    rollouter = _make_hpt_scheduler_rollouter()
    sample = _hpt_scheduler_source_sample(rollout_n=3)
    await rollouter.pending_queue.put(sample)
    await rollouter.pending_queue.put(None)

    await asyncio.wait_for(rollouter._processor_worker(), timeout=2)

    assert [int(call.non_tensor_batch["hpt_rollout_index"][0]) for call in rollouter.async_rollout_manager.calls] == [
        0,
        1,
        2,
    ]
    assert len(rollouter.hpt_rollout_gate.calls) == 1
    assert len(rollouter.message_queue_client.samples) == 1
    assert rollouter.total_generated_samples == 1
    assert rollouter.processed_sample_count == 1


@pytest.mark.asyncio
async def test_should_pause_generation_counts_hpt_accumulator_partial_storage():
    rollouter = _make_hpt_scheduler_rollouter()
    rollouter.max_queue_size = 5
    rollouter.max_completed_samples = 5
    rollouter.message_queue_client.samples = [object()] * 4
    rollouter.hpt_rollout_accumulator.add(
        HptTrajectoryAttemptResult(
            group_uid="group-a",
            prompt_uid="prompt-a",
            rollout_index=0,
            payload=_generated_attempt_batch(0),
            failed=False,
            failure_reason=None,
        )
    )
    rollouter.hpt_rollout_accumulator.add(
        HptTrajectoryAttemptResult(
            group_uid="group-a",
            prompt_uid="prompt-a",
            rollout_index=1,
            payload=_generated_attempt_batch(1),
            failed=False,
            failure_reason=None,
        )
    )
    rollouter.hpt_rollout_accumulator.add(
        HptTrajectoryAttemptResult(
            group_uid="group-b",
            prompt_uid="prompt-b",
            rollout_index=0,
            payload=_generated_attempt_batch(0),
            failed=False,
            failure_reason=None,
        )
    )

    assert await rollouter._should_pause_generation() is True
