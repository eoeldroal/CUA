import asyncio
from types import SimpleNamespace

import httpx
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymRemoteError
from verl.experimental.fully_async_policy.detach_utils import RolloutSample
from verl.experimental.fully_async_policy.detach_utils import prepare_single_generation_data
from verl.experimental.fully_async_policy.fully_async_rollouter import FullyAsyncRollouter
from verl.protocol import DataProto
from verl.utils.rollout_trace import RolloutTraceConfig

from tests.experimental.agent_loop.test_agent_loop_extra_fields_schema_on_cpu import _FakeTokenizer

_RollouterImpl = FullyAsyncRollouter.__ray_actor_class__


class _FakeManager:
    def __init__(self, exc=None, ret=None):
        self.exc = exc
        self.ret = ret

    async def generate_sequences_single(self, full_batch):
        del full_batch
        if self.exc is not None:
            raise self.exc
        return self.ret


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


class _FakeWrappedTimeout(Exception):
    def as_instanceof_cause(self):
        return httpx.ReadTimeout("wrapped timeout")


class _FakeWrappedWebOsGymRewardTimeout(Exception):
    def as_instanceof_cause(self):
        return WebOsGymRemoteError(
            op="reward",
            session_id=1807972803,
            task_id="spreadsheet_create_demographic_proportion_summary_tables_3_5",
            error_type="TIMEOUT",
            message="Deadline exceeded in observe",
        )


class _FakeHptGate:
    def __init__(self):
        self.calls = []

    def route_rollout_sample(self, *args, **kwargs):
        self.calls.append((args, kwargs))

    def statistics(self):
        return {"hpt/num_sft_routed": 0, "hpt/num_rl_routed": len(self.calls), "hpt/missing_tau_count": 0}


class _FakeRolloutManager:
    def __init__(self, server_count: int):
        self.server_handles = [object()] * server_count


def _minimal_output() -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[201, 202],
        response_mask=[1, 1],
        response_logprobs=[-0.1, -0.2],
        multi_modal_data=None,
        reward_score=0.0,
        num_turns=1,
        metrics=AgentLoopMetrics(),
        extra_fields={},
    )


class _TimeoutWorker(AgentLoopWorker):
    def __init__(self):
        self.rollout_config = OmegaConf.create(
            {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 50,
                "repetition_penalty": 1.0,
                "calculate_log_probs": True,
                "prompt_length": 16,
                "response_length": 64,
                "val_kwargs": {"temperature": 0.0, "top_p": 1.0, "top_k": -1},
                "agent": {"default_agent_loop": "web_tool_agent"},
            }
        )
        self.tokenizer = _FakeTokenizer()
        self.raw_calls = []

    async def _run_raw_agent_loop(
        self,
        sampling_params: dict,
        trajectory: dict,
        *,
        agent_name: str,
        trace: bool = True,
        **kwargs,
    ) -> AgentLoopOutput:
        self.raw_calls.append(
            {
                "sampling_params": sampling_params,
                "trajectory": dict(trajectory),
                "agent_name": agent_name,
                "trace": trace,
                "kwargs": dict(kwargs),
            }
        )
        if trajectory["rollout_n"] == 2:
            raise httpx.ReadTimeout("replica 2 timed out")
        return _minimal_output()


class _ManagerViaWorker:
    def __init__(self, worker):
        self.worker = worker

    async def generate_sequences_single(self, full_batch):
        return await self.worker.generate_sequences(full_batch)


def _generated_batch_with_infra_abort() -> DataProto:
    batch = TensorDict(
        {
            "prompts": torch.ones(2, 4, dtype=torch.long),
            "responses": torch.ones(2, 8, dtype=torch.long),
            "response_mask": torch.ones(2, 8, dtype=torch.long),
            "input_ids": torch.ones(2, 12, dtype=torch.long),
            "attention_mask": torch.ones(2, 12, dtype=torch.long),
            "position_ids": torch.arange(12, dtype=torch.long).unsqueeze(0).repeat(2, 1),
            "rollout_log_probs": torch.zeros(2, 8, dtype=torch.float32),
            "rm_scores": torch.zeros(2, 8, dtype=torch.float32),
        },
        batch_size=2,
    )
    return DataProto(
        batch=batch,
        non_tensor_batch={
            "uid": np.array(["sample-a", "sample-a"], dtype=object),
            "index": np.array([7, 7], dtype=object),
            "task_id": np.array(["task-123", "task-123"], dtype=object),
            "infra_abort": np.array([False, True], dtype=object),
            "infra_abort_details": np.array(
                [
                    None,
                    {
                        "server_id": "student-replica-0",
                        "image_count": 17,
                        "remote_generate_ms": 123.4,
                        "response_token_count": 0,
                    },
                ],
                dtype=object,
            ),
        },
    )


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


@pytest.mark.asyncio
async def test_set_max_required_samples_requires_explicit_inflight_cap():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.config = OmegaConf.create(
        {
            "async_training": {
                "staleness_threshold": 1.0,
                "trigger_parameter_sync_step": 2,
            },
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": 4},
                "rollout": {"n": 8},
            },
        }
    )
    rollouter.required_samples = 4
    rollouter.staleness_threshold = 1.0
    rollouter.total_rollout_steps = 320
    rollouter.async_rollout_manager = _FakeRolloutManager(server_count=4)
    rollouter.lock = asyncio.Lock()

    with pytest.raises(ValueError, match="max_inflight_prompt_groups must be set explicitly"):
        await rollouter.set_max_required_samples()


@pytest.mark.asyncio
async def test_set_max_required_samples_allows_inflight_cap_to_exceed_completed_budget():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.config = OmegaConf.create(
        {
            "async_training": {
                "staleness_threshold": 1.0,
                "trigger_parameter_sync_step": 2,
                "max_inflight_prompt_groups": 32,
                "max_completed_prompt_groups": 16,
            },
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": 4},
                "rollout": {"n": 8},
            },
        }
    )
    rollouter.required_samples = 4
    rollouter.staleness_threshold = 1.0
    rollouter.total_rollout_steps = 320
    rollouter.async_rollout_manager = _FakeRolloutManager(server_count=4)
    rollouter.lock = asyncio.Lock()

    await rollouter.set_max_required_samples()

    assert rollouter.max_required_samples == 16
    assert rollouter.max_completed_samples == 16
    assert rollouter.max_queue_size == 16
    assert rollouter.max_concurrent_samples == 32


@pytest.mark.asyncio
async def test_should_pause_generation_uses_completed_budget_not_started_staleness_count():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.max_queue_size = 16
    rollouter.max_required_samples = 16
    rollouter.max_completed_samples = 16
    rollouter.completed_samples = 0
    rollouter.staleness_samples = 999
    rollouter.paused = False

    assert await rollouter._should_pause_generation() is False

    rollouter.completed_samples = 16
    assert await rollouter._should_pause_generation() is True


@pytest.mark.asyncio
async def test_process_single_sample_streaming_drops_completed_group_over_budget_before_queue_put(capsys):
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _FakeManager(ret=_generated_batch_with_infra_abort())
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.hpt_rollout_gate = None
    rollouter.max_completed_samples = 1
    rollouter.completed_samples = 1
    rollouter.staleness_samples = 1
    rollouter.active_tasks = set()
    rollouter.pending_queue = asyncio.Queue()
    rollouter.max_required_samples = 1
    rollouter.required_samples = 1
    rollouter.staleness_threshold = 1.0
    rollouter.max_queue_size = 1
    rollouter.max_concurrent_samples = 1
    rollouter.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 2}}})
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    rollouter.lock = asyncio.Lock()
    sample = RolloutSample(
        full_batch=SimpleNamespace(non_tensor_batch={"task_id": ["task-over"], "index": [9]}),
        sample_id="sample_over_budget",
        epoch=0,
        rollout_status={},
    )

    await rollouter._process_single_sample_streaming(sample)

    captured = capsys.readouterr()
    assert "Dropped over-budget completed sample group" in captured.out
    assert "sample_over_budget" in captured.out
    assert "task-over" in captured.out
    assert rollouter.message_queue_client.samples == []
    assert rollouter.total_generated_samples == 0
    assert rollouter.dropped_stale_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.completed_samples == 1


@pytest.mark.asyncio
async def test_wait_for_active_task_allows_task_to_reserve_completed_slot():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.lock = asyncio.Lock()
    rollouter.active_tasks = set()
    rollouter.max_completed_samples = 1
    rollouter.completed_samples = 0
    rollouter.staleness_samples = 0

    async def reserve_completed_slot():
        assert await rollouter._reserve_completed_sample_slot() is True

    task = asyncio.create_task(reserve_completed_slot())
    rollouter.active_tasks.add(task)

    await asyncio.wait_for(rollouter._wait_for_one_active_task(), timeout=1)

    assert task.done()
    assert rollouter.active_tasks == set()
    assert rollouter.completed_samples == 1
    assert rollouter.staleness_samples == 1


@pytest.mark.asyncio
async def test_process_single_sample_streaming_drops_infra_aborted_hpt_group_before_gate_and_queue(capsys):
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _FakeManager(ret=_generated_batch_with_infra_abort())
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.hpt_rollout_gate = _FakeHptGate()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    sample = RolloutSample(
        full_batch=SimpleNamespace(non_tensor_batch={"task_id": ["task-123"], "index": [7]}),
        sample_id="sample_abort",
        epoch=0,
        rollout_status={},
    )

    await rollouter._process_single_sample_streaming(sample)

    captured = capsys.readouterr()
    assert "Dropped infra-aborted sample group" in captured.out
    assert "sample_abort" in captured.out
    assert "task-123" in captured.out
    assert "abort_rows=1" in captured.out
    assert "first_abort_server_id='student-replica-0'" in captured.out
    assert "first_abort_image_count=17" in captured.out
    assert rollouter.hpt_rollout_gate.calls == []
    assert rollouter.processed_sample_count == 1
    assert rollouter.total_generated_samples == 0
    assert rollouter.message_queue_client.samples == []


@pytest.mark.asyncio
async def test_queue_completed_legacy_sample_reports_nominal_trajectory_capacity_without_scheduler_attr():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.hpt_rollout_gate = None
    rollouter.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 2}}})
    rollouter.max_completed_samples = 4
    rollouter.completed_samples = 0
    rollouter.staleness_samples = 0
    rollouter.active_tasks = set()
    rollouter.pending_queue = asyncio.Queue()
    rollouter.max_required_samples = 4
    rollouter.required_samples = 1
    rollouter.staleness_threshold = 1.0
    rollouter.max_queue_size = 4
    rollouter.max_concurrent_samples = 5
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    rollouter.lock = asyncio.Lock()
    sample = RolloutSample(
        full_batch=SimpleNamespace(non_tensor_batch={"task_id": ["task-legacy"], "index": [1]}),
        sample_id="sample_legacy",
        epoch=0,
        rollout_status={},
    )

    await rollouter._queue_completed_rollout_sample(
        sample,
        source_batch=sample.full_batch,
        generated_batch=_generated_attempt_batch(0),
        group_uid="uid_sample_legacy",
    )

    assert len(rollouter.message_queue_client.samples) == 1
    assert sample.rollout_status["static/max_concurrent_trajectories"] == 10
    assert rollouter.total_generated_samples == 1
    assert rollouter.processed_sample_count == 1


@pytest.mark.asyncio
async def test_fit_propagates_streaming_generation_exception(monkeypatch):
    def create_task_without_callback(coro, name: str, task_set: set | None = None):
        task = asyncio.create_task(coro, name=name)
        if task_set is not None:
            task_set.add(task)
        return task

    monkeypatch.setattr(
        "verl.experimental.fully_async_policy.fully_async_rollouter.safe_create_task",
        create_task_without_callback,
    )
    rollouter = object.__new__(_RollouterImpl)
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.lock = asyncio.Lock()
    rollouter.paused = False
    rollouter._resume_event = asyncio.Event()

    async def fail_streaming_generation():
        async with rollouter.lock:
            rollouter.running = False
        raise RuntimeError("scheduler validation failed")

    async def monitor_until_stopped():
        while getattr(rollouter, "running", False):
            await asyncio.sleep(0.001)

    rollouter._streaming_generation_main = fail_streaming_generation
    rollouter._async_monitor_loop = monitor_until_stopped

    with pytest.raises(RuntimeError, match="scheduler validation failed"):
        await rollouter.fit()


@pytest.mark.asyncio
async def test_process_single_sample_streaming_drops_timeout_group_after_real_repeat_and_gather_path(capsys):
    RolloutTraceConfig.reset()
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "n": 6,
                    "multi_turn": {"enable": True},
                }
            }
        }
    )
    full_batch = prepare_single_generation_data(
        {
            "raw_prompt": np.array([[{"role": "user", "content": "task"}]], dtype=object),
            "agent_name": np.array(["web_tool_agent"], dtype=object),
            "uid": np.array(["sample-a"], dtype=object),
            "index": np.array([7], dtype=object),
            "task_id": np.array(["task-123"], dtype=object),
        },
        config,
    )
    full_batch.meta_info["global_steps"] = 12
    full_batch.meta_info["validate"] = False

    worker = _TimeoutWorker()
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _ManagerViaWorker(worker)
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    sample = RolloutSample(
        full_batch=full_batch,
        sample_id="sample_0",
        epoch=0,
        rollout_status={},
    )

    await rollouter._process_single_sample_streaming(sample)

    captured = capsys.readouterr()
    assert "Dropped timeout sample group" in captured.out
    assert "sample_0" in captured.out
    assert "task-123" in captured.out
    assert "index=7" in captured.out
    assert len(worker.raw_calls) == 6
    assert sorted(call["trajectory"]["rollout_n"] for call in worker.raw_calls) == [0, 1, 2, 3, 4, 5]
    assert rollouter.timeout_dropped_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.total_generated_samples == 0
    assert rollouter.message_queue_client.samples == []


@pytest.mark.asyncio
async def test_process_single_sample_streaming_reraises_non_timeout_failure():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _FakeManager(exc=RuntimeError("boom"))
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    sample = RolloutSample(full_batch=SimpleNamespace(non_tensor_batch={}), sample_id="sample_1", epoch=0, rollout_status={})

    with pytest.raises(RuntimeError, match="boom"):
        await rollouter._process_single_sample_streaming(sample)

    assert rollouter.timeout_dropped_samples == 0
    assert rollouter.processed_sample_count == 0
    assert rollouter.message_queue_client.samples == []


@pytest.mark.asyncio
async def test_process_single_sample_streaming_drops_wrapped_timeout_failure():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _FakeManager(exc=_FakeWrappedTimeout())
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    sample = RolloutSample(
        full_batch=SimpleNamespace(non_tensor_batch={"task_id": ["task-xyz"], "index": [3]}),
        sample_id="sample_wrapped",
        epoch=0,
        rollout_status={},
    )

    await rollouter._process_single_sample_streaming(sample)

    assert rollouter.timeout_dropped_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.message_queue_client.samples == []


@pytest.mark.asyncio
async def test_process_single_sample_streaming_drops_web_osgym_reward_timeout_before_queue(capsys):
    exc = WebOsGymRemoteError(
        op="reward",
        session_id=1807972803,
        task_id="spreadsheet_create_demographic_proportion_summary_tables_3_5",
        error_type="TIMEOUT",
        message="Deadline exceeded in observe",
    )
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _FakeManager(exc=exc)
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    sample = RolloutSample(
        full_batch=SimpleNamespace(non_tensor_batch={"task_id": ["task-xyz"], "index": [3]}),
        sample_id="sample_web_osgym_reward_timeout",
        epoch=0,
        rollout_status={},
    )

    await rollouter._process_single_sample_streaming(sample)

    captured = capsys.readouterr()
    assert "Dropped Web/OSGym infra-failed sample group" in captured.out
    assert "sample_web_osgym_reward_timeout" in captured.out
    assert "op='reward'" in captured.out
    assert "error_type='TIMEOUT'" in captured.out
    assert rollouter.timeout_dropped_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.total_generated_samples == 0
    assert rollouter.message_queue_client.samples == []


@pytest.mark.asyncio
async def test_process_single_sample_streaming_drops_wrapped_web_osgym_reward_timeout():
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _FakeManager(exc=_FakeWrappedWebOsGymRewardTimeout())
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    sample = RolloutSample(
        full_batch=SimpleNamespace(non_tensor_batch={"task_id": ["task-xyz"], "index": [3]}),
        sample_id="sample_wrapped_web_osgym",
        epoch=0,
        rollout_status={},
    )

    await rollouter._process_single_sample_streaming(sample)

    assert rollouter.timeout_dropped_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.message_queue_client.samples == []


@pytest.mark.asyncio
async def test_process_single_sample_streaming_drops_ray_wrapped_web_osgym_reward_timeout_string():
    exc = RuntimeError(
        "Task generation_task failed with exception: Failed to deserialize exception. "
        "Original exception: ray.exceptions.RayTaskError: Web/OSGym reward failed, "
        "session_id=1807972803, "
        "task_id='spreadsheet_create_demographic_proportion_summary_tables_3_5', "
        "error_type=TIMEOUT, message=Deadline exceeded in observe"
    )
    rollouter = object.__new__(_RollouterImpl)
    rollouter.async_rollout_manager = _FakeManager(exc=exc)
    rollouter.message_queue_client = _FakeMessageQueueClient()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    sample = RolloutSample(
        full_batch=SimpleNamespace(non_tensor_batch={"task_id": ["task-xyz"], "index": [3]}),
        sample_id="sample_ray_wrapped_web_osgym",
        epoch=0,
        rollout_status={},
    )

    await rollouter._process_single_sample_streaming(sample)

    assert rollouter.timeout_dropped_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.message_queue_client.samples == []
