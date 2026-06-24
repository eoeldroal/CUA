from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import DeferredAgentLoopOutputs
from verl.experimental.fully_async_policy.hpt_rollout_accumulator import (
    HptPromptGroupAccumulator,
    HptTrajectoryAttemptResult,
)
from verl.experimental.fully_async_policy.detach_utils import addition_process
from verl.protocol import DataProto


def _attempt_dataproto(row_id: str, score: float) -> DataProto:
    return DataProto(
        batch=TensorDict(
            {
                "responses": torch.tensor([[len(row_id), int(score * 10)]], dtype=torch.long),
                "response_mask": torch.ones((1, 2), dtype=torch.long),
                "rm_scores": torch.tensor([[score, 0.0]], dtype=torch.float32),
            },
            batch_size=1,
        ),
        non_tensor_batch={
            "row_id": np.array([row_id], dtype=object),
            "success": np.array([score], dtype=object),
        },
        meta_info={"metrics": [{"attempt": row_id}]},
    )


def _agent_loop_attempt_dataproto(row_id: str, generate_time: float, tool_time: float) -> DataProto:
    return DataProto(
        batch=TensorDict(
            {
                "responses": torch.tensor([[len(row_id), int(generate_time * 10)]], dtype=torch.long),
                "response_mask": torch.ones((1, 2), dtype=torch.long),
                "rm_scores": torch.tensor([[generate_time, 0.0]], dtype=torch.float32),
            },
            batch_size=1,
        ),
        non_tensor_batch={
            "row_id": np.array([row_id], dtype=object),
        },
        meta_info={
            "metrics": [
                {
                    "generate_sequences": generate_time,
                    "tool_calls": tool_time,
                    "num_preempted": 0,
                }
            ]
        },
    )


def _attempt_deferred(row_id: str, score: float, *, validate: bool = False) -> DeferredAgentLoopOutputs:
    return DeferredAgentLoopOutputs(
        raw_outputs=[SimpleNamespace(row_id=row_id, extra_fields={"success": score})],
        input_non_tensor_batch={
            "row_id": np.array([row_id], dtype=object),
            "success": np.array([score], dtype=object),
        },
        validate=validate,
    )


def _result(
    *,
    group_uid: str = "group-a",
    prompt_uid: str = "prompt-a",
    rollout_index: int,
    payload,
    failed: bool = False,
    failure_reason: str | None = None,
) -> HptTrajectoryAttemptResult:
    return HptTrajectoryAttemptResult(
        group_uid=group_uid,
        prompt_uid=prompt_uid,
        rollout_index=rollout_index,
        payload=payload,
        failed=failed,
        failure_reason=failure_reason,
    )


def test_accumulator_reconstructs_dataproto_group_in_rollout_index_order():
    accumulator = HptPromptGroupAccumulator(rollout_n=3)

    accumulator.add(_result(rollout_index=2, payload=_attempt_dataproto("r2", 0.2)))
    accumulator.add(_result(rollout_index=0, payload=_attempt_dataproto("r0", 0.0)))
    accumulator.add(_result(rollout_index=1, payload=_attempt_dataproto("r1", 0.1)))

    ready = accumulator.pop_ready()

    assert len(ready) == 1
    completed = ready[0]
    assert completed.group_uid == "group-a"
    assert completed.prompt_uid == "prompt-a"
    assert isinstance(completed.payload, DataProto)
    assert completed.payload.non_tensor_batch["row_id"].tolist() == ["r0", "r1", "r2"]
    assert completed.payload.non_tensor_batch["success"].tolist() == [0.0, 0.1, 0.2]
    assert completed.payload.batch["responses"].shape == (3, 2)
    assert completed.payload.meta_info["metrics"] == [{"attempt": "r0"}, {"attempt": "r1"}, {"attempt": "r2"}]
    assert accumulator.stranded_count() == 0


def test_accumulator_dataproto_group_can_enter_fully_async_addition_process():
    accumulator = HptPromptGroupAccumulator(rollout_n=3)

    accumulator.add(_result(rollout_index=2, payload=_agent_loop_attempt_dataproto("r2", 3.0, 0.3)))
    accumulator.add(_result(rollout_index=0, payload=_agent_loop_attempt_dataproto("r0", 1.0, 0.1)))
    accumulator.add(_result(rollout_index=1, payload=_agent_loop_attempt_dataproto("r1", 2.0, 0.2)))

    completed = accumulator.pop_ready()[0]
    processed = addition_process(completed.payload)

    assert processed.non_tensor_batch["row_id"].tolist() == ["r0", "r1", "r2"]
    assert processed.non_tensor_batch["processing_times"] == [1.0, 2.0, 3.0]
    assert processed.non_tensor_batch["tool_calls_times"] == [0.1, 0.2, 0.3]


def test_accumulator_reconstructs_deferred_outputs_in_rollout_index_order():
    accumulator = HptPromptGroupAccumulator(rollout_n=3)

    accumulator.add(_result(rollout_index=1, payload=_attempt_deferred("r1", 0.1, validate=True)))
    accumulator.add(_result(rollout_index=2, payload=_attempt_deferred("r2", 0.2, validate=True)))
    accumulator.add(_result(rollout_index=0, payload=_attempt_deferred("r0", 0.0, validate=True)))

    completed = accumulator.pop_ready()[0]

    assert isinstance(completed.payload, DeferredAgentLoopOutputs)
    assert [output.row_id for output in completed.payload.raw_outputs] == ["r0", "r1", "r2"]
    assert completed.payload.input_non_tensor_batch["row_id"].tolist() == ["r0", "r1", "r2"]
    assert completed.payload.input_non_tensor_batch["success"].tolist() == [0.0, 0.1, 0.2]
    assert completed.payload.validate is True


def test_accumulator_marks_group_failed_when_any_attempt_fails():
    accumulator = HptPromptGroupAccumulator(rollout_n=3)

    accumulator.add(_result(rollout_index=0, payload=_attempt_dataproto("r0", 0.0)))
    accumulator.add(
        _result(
            rollout_index=1,
            payload=None,
            failed=True,
            failure_reason="web_osgym_reward_timeout",
        )
    )
    accumulator.add(_result(rollout_index=2, payload=_attempt_dataproto("r2", 0.2)))

    assert accumulator.pop_ready() == []
    failed = accumulator.pop_failed()

    assert len(failed) == 1
    assert failed[0].group_uid == "group-a"
    assert failed[0].prompt_uid == "prompt-a"
    assert failed[0].failure_reason == "web_osgym_reward_timeout"
    assert failed[0].completed_attempts == 1
    assert accumulator.stranded_count() == 0


def test_accumulator_rejects_duplicate_rollout_index_fail_closed():
    accumulator = HptPromptGroupAccumulator(rollout_n=3)

    accumulator.add(_result(rollout_index=0, payload=_attempt_dataproto("r0", 0.0)))

    with pytest.raises(ValueError, match="duplicate rollout_index"):
        accumulator.add(_result(rollout_index=0, payload=_attempt_dataproto("r0-dup", 0.5)))


def test_accumulator_rejects_dataproto_attempt_with_misaligned_metrics_fail_closed():
    accumulator = HptPromptGroupAccumulator(rollout_n=1)
    payload = _agent_loop_attempt_dataproto("r0", 1.0, 0.1)
    payload.meta_info["metrics"] = [
        {"generate_sequences": 1.0, "tool_calls": 0.1, "num_preempted": 0},
        {"generate_sequences": 2.0, "tool_calls": 0.2, "num_preempted": 0},
    ]

    accumulator.add(_result(rollout_index=0, payload=payload))

    with pytest.raises(ValueError, match="metrics row count"):
        accumulator.pop_ready()


def test_accumulator_rejects_dataproto_attempt_without_metrics_fail_closed():
    accumulator = HptPromptGroupAccumulator(rollout_n=1)
    payload = _agent_loop_attempt_dataproto("r0", 1.0, 0.1)
    payload.meta_info.pop("metrics")

    accumulator.add(_result(rollout_index=0, payload=payload))

    with pytest.raises(ValueError, match="missing metrics"):
        accumulator.pop_ready()


def test_accumulator_counts_partial_completed_attempt_storage_with_queue_groups():
    accumulator = HptPromptGroupAccumulator(rollout_n=3)

    accumulator.add(_result(group_uid="group-a", rollout_index=0, payload=_attempt_dataproto("a0", 0.0)))
    accumulator.add(_result(group_uid="group-a", rollout_index=1, payload=_attempt_dataproto("a1", 0.1)))
    accumulator.add(_result(group_uid="group-b", rollout_index=0, payload=_attempt_dataproto("b0", 0.0)))

    assert accumulator.stranded_count() == 3
    assert accumulator.completed_attempt_storage_count(queue_size=3) == 12
    assert accumulator.has_completed_attempt_storage_capacity(queue_size=3, max_completed_prompt_groups=5)
    assert accumulator.completed_attempt_storage_count(queue_size=4) == 15
    assert not accumulator.has_completed_attempt_storage_capacity(queue_size=4, max_completed_prompt_groups=5)
