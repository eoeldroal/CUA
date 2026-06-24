from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import ray
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, DeferredAgentLoopOutputs
from verl.experimental.fully_async_policy.detach_utils import RolloutSample, prepare_single_generation_data
from verl.experimental.fully_async_policy.fully_async_rollouter import FullyAsyncRollouter
from verl.experimental.fully_async_policy.fully_async_trainer import FullyAsyncTrainer
from verl.experimental.fully_async_policy.hpt_gate import build_hpt_rollout_gate
from verl.experimental.fully_async_policy.hpt_payload import HptSftPayload
from verl.experimental.fully_async_policy.hpt_rollout_accumulator import (
    HptPromptGroupAccumulator,
)
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn

_RollouterImpl = FullyAsyncRollouter.__ray_actor_class__
_TrainerImpl = FullyAsyncTrainer.__ray_actor_class__
_QWEN37_MIXED_SMOKE_TRAIN_PARQUET = Path(
    "data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet"
)
_QWEN37_MIXED_SMOKE_PROMPT_UIDS = (
    "tau_smoke_spreadsheet_bold_header_1_2",
    "qwen37_tau_missing:spreadsheet_annual_change_rate_1_2",
    "tau_smoke_spreadsheet_calculate_product_prices_1_2",
    "qwen37_tau_missing:spreadsheet_bgcolor_column_1_2",
)


class _TinyChatTokenizer:
    pad_token_id = 0
    padding_side = "right"

    _ROLE_PREFIX = {
        "system": 10,
        "user": 20,
        "assistant": 30,
        "tool": 40,
    }
    _ROLE_SUFFIX = {
        "system": 11,
        "user": 21,
        "assistant": 31,
        "tool": 41,
    }

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=False,
        tools=None,
        return_dict=False,
        **kwargs,
    ):
        del tools, kwargs
        token_ids = []
        for message in messages:
            role = message["role"]
            token_ids.append(self._ROLE_PREFIX[role])
            token_ids.extend(self._content_token_ids(message.get("content", "")))
            token_ids.append(self._ROLE_SUFFIX[role])
        if add_generation_prompt:
            token_ids.append(self._ROLE_PREFIX["assistant"])
        if return_dict:
            return {
                "input_ids": torch.tensor([token_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
            }
        return token_ids if tokenize else self.decode(token_ids, skip_special_tokens=False)

    def pad(self, encoded, *, padding, max_length, return_tensors, return_attention_mask=True):
        assert padding == "max_length"
        assert return_tensors == "pt"
        ids = list(encoded["input_ids"])
        pad_width = max_length - len(ids)
        if pad_width < 0:
            raise ValueError("sequence is longer than max_length")
        if self.padding_side == "left":
            padded = [self.pad_token_id] * pad_width + ids
            attention = [0] * pad_width + [1] * len(ids)
        else:
            padded = ids + [self.pad_token_id] * pad_width
            attention = [1] * len(ids) + [0] * pad_width
        result = {"input_ids": torch.tensor([padded], dtype=torch.long)}
        if return_attention_mask:
            result["attention_mask"] = torch.tensor([attention], dtype=torch.long)
        return result

    def decode(self, token_ids, skip_special_tokens=True):
        chars = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id >= 1000:
                chars.append(chr(token_id - 1000))
            elif not skip_special_tokens:
                chars.append(f"<{token_id}>")
        return "".join(chars)

    @staticmethod
    def _content_token_ids(content):
        if isinstance(content, str):
            return [1000 + ord(ch) for ch in content]
        token_ids = []
        for item in content:
            if item.get("type") == "text":
                token_ids.extend(1000 + ord(ch) for ch in item.get("text", ""))
            elif item.get("type") == "image":
                token_ids.append(9001)
        return token_ids


class _PromptAwareGenerationManager:
    def __init__(self, generated_by_prompt_uid):
        self.generated_by_prompt_uid = generated_by_prompt_uid
        self.seen_prompt_uids = []

    async def generate_sequences_single(self, full_batch):
        prompt_uid = full_batch.non_tensor_batch["prompt_uid"][0]
        self.seen_prompt_uids.append(prompt_uid)
        return self.generated_by_prompt_uid[prompt_uid]


class _TrajectoryAttemptGenerationManager:
    def __init__(self, *, scores: list[float], min_step_start: int = 100, max_step_start: int = 200):
        self.scores = scores
        self.min_step_start = min_step_start
        self.max_step_start = max_step_start
        self.seen_rollout_indexes = []

    async def generate_sequences_single(self, full_batch):
        assert len(full_batch) == 1
        rollout_index = int(full_batch.non_tensor_batch["hpt_rollout_index"][0])
        self.seen_rollout_indexes.append(rollout_index)
        return _generated_dataproto(
            scores=[self.scores[rollout_index]],
            min_step=self.min_step_start + rollout_index,
            max_step=self.max_step_start + rollout_index,
            reward_start=0.3 + rollout_index,
        )


class _PickledQueueClient:
    def __init__(self):
        self.payloads = []
        self.read_index = 0

    async def put_sample(self, sample):
        self.payloads.append(sample)
        return True

    async def get_sample(self):
        if self.read_index >= len(self.payloads):
            return None, 0
        payload = self.payloads[self.read_index]
        self.read_index += 1
        return payload, len(self.payloads) - self.read_index

    async def get_statistics(self):
        return {
            "queue_size": len(self.payloads) - self.read_index,
            "total_produced": len(self.payloads),
            "total_consumed": self.read_index,
            "dropped_samples": 0,
            "max_queue_size": 100,
        }


def _messages(label: str) -> list[dict]:
    return [
        {"role": "system", "content": "S"},
        {"role": "user", "content": f"Q-{label}"},
        {"role": "assistant", "content": "A"},
        {"role": "tool", "content": "O"},
        {"role": "assistant", "content": "B"},
    ]


def _config(tau_dataset_path: str, *, gamma: float = 0.25, beta: float = 0.7, rollout_n: int = 4):
    return OmegaConf.create(
        {
            "async_hpt": {
                "enabled": True,
                "gamma": gamma,
                "beta": beta,
                "alpha": 1.0,
                "loss_aggregation": "prompt_equal",
                "rl_old_logprob_source": "rollout",
                "tau_dataset_path": tau_dataset_path,
                "success_score_key": "success",
                "success_threshold": 0.0,
                "fail_on_missing_tau": False,
            },
            "algorithm": {
                "adv_estimator": "grpo",
                "norm_adv_by_std_in_grpo": False,
                "rollout_correction": {
                    "bypass_mode": False,
                    "rollout_is": None,
                    "rollout_rs": None,
                },
            },
            "actor_rollout_ref": {
                "model": {"path": "dummy"},
                "actor": {
                    "policy_loss": {
                        "loss_mode": "vanilla",
                    },
                },
                "rollout": {
                    "name": "sglang",
                    "n": rollout_n,
                    "temperature": 1.0,
                    "prompt_length": 32,
                    "response_length": 32,
                    "calculate_log_probs": True,
                    "multi_turn": {
                        "enable": True,
                        "web_osgym_window_enable": False,
                        "web_osgym_window_history_n": 5,
                        "web_osgym_window_supervision_block_size": 1,
                    },
                },
            },
            "trainer": {
                "balance_batch": False,
            },
        }
    )


def _write_tau_dataset(tmp_path, prompt_uids: list[str]) -> str:
    tau_path = tmp_path / "tau.parquet"
    pd.DataFrame(
        [{"prompt_uid": prompt_uid, "tau_messages": _messages(prompt_uid)} for prompt_uid in prompt_uids]
    ).to_parquet(tau_path)
    return str(tau_path)


def _source_sample(prompt_uid: str, sample_id: str, config) -> RolloutSample:
    full_batch = prepare_single_generation_data(
        {
            "prompts": torch.ones(1, 3, dtype=torch.long),
            "prompt_uid": np.array([prompt_uid], dtype=object),
            "raw_prompt": _object_array([[{"role": "user", "content": prompt_uid}]]),
            "index": np.array([prompt_uid], dtype=object),
        },
        config,
    )
    return RolloutSample(full_batch=full_batch, sample_id=sample_id, epoch=0, rollout_status={})


def _source_samples_from_parquet(parquet_path: Path, config) -> list[RolloutSample]:
    dataset = RLHFDataset(
        data_files=str(parquet_path),
        tokenizer=_TinyChatTokenizer(),
        config=OmegaConf.create(
            {
                "prompt_key": "prompt",
                "max_prompt_length": 4096,
                "filter_overlong_prompts": False,
            }
        ),
    )
    samples: list[RolloutSample] = []
    for batch_dict in DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn):
        prompt_uid = str(batch_dict["prompt_uid"][0])
        samples.append(
            RolloutSample(
                full_batch=prepare_single_generation_data(batch_dict, config),
                sample_id=prompt_uid.replace(":", "_"),
                epoch=0,
                rollout_status={},
            )
        )
    return samples


def _generated_dataproto(
    *,
    scores: list[float],
    min_step: int,
    max_step: int,
    reward_start: float = 0.1,
) -> DataProto:
    rows = len(scores)
    prompt_width = 32
    response_width = 32
    prompts = torch.arange(prompt_width, dtype=torch.long).unsqueeze(0).repeat(rows, 1)
    responses = torch.arange(response_width, dtype=torch.long).unsqueeze(0).repeat(rows, 1) + 100
    input_ids = torch.cat([prompts, responses], dim=-1)
    attention_mask = torch.ones(rows, prompt_width + response_width, dtype=torch.long)
    position_ids = torch.arange(prompt_width + response_width, dtype=torch.long).unsqueeze(0).repeat(rows, 1)
    response_mask = torch.ones(rows, response_width, dtype=torch.long)
    rm_scores = torch.zeros(rows, response_width, dtype=torch.float32)
    rm_scores[:, -1] = torch.arange(rows, dtype=torch.float32) * 0.1 + reward_start

    return DataProto.from_dict(
        tensors={
            "prompts": prompts,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "response_mask": response_mask,
            "rollout_log_probs": torch.full((rows, response_width), -0.5, dtype=torch.float32),
            "rm_scores": rm_scores,
        },
        non_tensors={
            "extra_info": np.array([{"success": score, "row": idx} for idx, score in enumerate(scores)], dtype=object),
            "min_global_steps": np.array([min_step] * rows, dtype=object),
            "max_global_steps": np.array([max_step] * rows, dtype=object),
            "index": np.array([idx for idx in range(rows)], dtype=object),
        },
        meta_info={
            "metrics": [{"generate_sequences": 0.1 + idx * 0.01, "tool_calls": 0.02} for idx in range(rows)],
        },
    )


def _generated_deferred(scores: list[float], *, min_step: int, max_step: int) -> DeferredAgentLoopOutputs:
    raw_outputs = []
    for idx, score in enumerate(scores):
        raw_outputs.append(
            AgentLoopOutput(
                prompt_ids=[1, 2, idx],
                response_ids=[10 + idx, 20 + idx, 30 + idx],
                response_mask=[1, 1, 1],
                response_logprobs=[-0.1, -0.2, -0.3],
                reward_score=0.2 + idx * 0.1,
                num_turns=1,
                metrics=AgentLoopMetrics(generate_sequences=0.2, tool_calls=0.03),
                extra_fields={
                    "reward_extra_info": {"success": score},
                    "min_global_steps": min_step,
                    "max_global_steps": max_step,
                },
            )
        )

    return DeferredAgentLoopOutputs(
        raw_outputs=raw_outputs,
        input_non_tensor_batch={
            "raw_prompt": _object_array(
                [[{"role": "user", "content": f"deferred-{idx}"}] for idx in range(len(scores))]
            ),
            "index": np.array([idx for idx in range(len(scores))], dtype=object),
        },
        validate=False,
    )


def _object_array(values: list[object]) -> np.ndarray:
    array = np.empty(len(values), dtype=object)
    for idx, value in enumerate(values):
        array[idx] = value
    return array


def _make_rollouter(config, generated_by_prompt_uid, queue_client):
    rollouter = object.__new__(_RollouterImpl)
    rollouter.config = config
    rollouter.async_rollout_manager = _PromptAwareGenerationManager(generated_by_prompt_uid)
    rollouter.message_queue_client = queue_client
    rollouter.hpt_rollout_gate = build_hpt_rollout_gate(config)
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    rollouter.staleness_samples = 0
    rollouter.completed_samples = 0
    rollouter.active_tasks = set()
    rollouter.pending_queue = asyncio.Queue()
    rollouter.max_required_samples = 12
    rollouter.max_completed_samples = 100
    rollouter.required_samples = 4
    rollouter.staleness_threshold = 0.5
    rollouter.max_queue_size = 100
    rollouter.max_concurrent_samples = 12
    rollouter.lock = asyncio.Lock()
    return rollouter


def _enable_trajectory_scheduler(config) -> None:
    OmegaConf.update(config, "async_hpt.trajectory_scheduler.enabled", True, merge=True)
    OmegaConf.update(config, "actor_rollout_ref.rollout.mode", "async", merge=True)
    OmegaConf.update(config, "async_training.partial_rollout", False, merge=True)


def _make_trajectory_scheduler_rollouter(config, manager, queue_client):
    rollouter = object.__new__(_RollouterImpl)
    rollouter.config = config
    rollouter.async_rollout_manager = manager
    rollouter.message_queue_client = queue_client
    rollouter.hpt_rollout_gate = build_hpt_rollout_gate(config)
    rollouter.hpt_rollout_accumulator = HptPromptGroupAccumulator(rollout_n=int(config.actor_rollout_ref.rollout.n))
    rollouter.hpt_scheduler_groups = {}
    rollouter.hpt_closed_group_uids = set()
    rollouter.total_generated_samples = 0
    rollouter.dropped_stale_samples = 0
    rollouter.timeout_dropped_samples = 0
    rollouter.processed_sample_count = 0
    rollouter.staleness_samples = 0
    rollouter.completed_samples = 0
    rollouter.active_tasks = set()
    rollouter.pending_queue = asyncio.Queue()
    rollouter.max_required_samples = 12
    rollouter.max_completed_samples = 100
    rollouter.required_samples = 1
    rollouter.staleness_threshold = 0.5
    rollouter.max_queue_size = 100
    rollouter.max_concurrent_samples = 12
    rollouter.max_concurrent_trajectory_attempts = int(config.actor_rollout_ref.rollout.n)
    rollouter.lock = asyncio.Lock()
    rollouter.paused = False
    rollouter._resume_event = asyncio.Event()
    rollouter._resume_event.set()
    return rollouter


async def _drain_active_tasks(rollouter):
    while rollouter.active_tasks:
        await rollouter._wait_for_one_active_task()


async def _trainer_get_batch(config, tokenizer, queue_client, required_samples: int):
    trainer = object.__new__(_TrainerImpl)
    trainer.config = config
    trainer.tokenizer = tokenizer
    trainer.processor = None
    trainer.required_samples = required_samples
    trainer.message_queue_client = queue_client
    _epoch, batch = await trainer._get_samples_from_queue()
    return batch


@pytest.mark.asyncio
async def test_hpt_trajectory_scheduler_rollouter_queue_trainer_integration(tmp_path):
    tau_path = _write_tau_dataset(tmp_path, ["unused-tau-prompt"])
    config = _config(tau_path, gamma=0.25, beta=0.7)
    _enable_trajectory_scheduler(config)
    queue_client = _PickledQueueClient()
    manager = _TrajectoryAttemptGenerationManager(scores=[1.0, 0.0, 0.5, 1.0])
    rollouter = _make_trajectory_scheduler_rollouter(config, manager, queue_client)
    sample = _source_sample("p-scheduler-rl", "sample_scheduler_rl", config)

    await rollouter._submit_hpt_trajectory_attempts(sample)
    await _drain_active_tasks(rollouter)

    assert manager.seen_rollout_indexes == [0, 1, 2, 3]
    assert rollouter.total_generated_samples == 1
    assert rollouter.processed_sample_count == 1
    assert rollouter.hpt_rollout_gate.statistics() == {
        "hpt/num_sft_routed": 0,
        "hpt/num_rl_routed": 1,
        "hpt/missing_tau_count": 0,
    }
    assert len(queue_client.payloads) == 1
    queued_sample = ray.cloudpickle.loads(queue_client.payloads[0])
    assert queued_sample.hpt_route.is_sft is False
    assert queued_sample.hpt_route.prompt_uid == "p-scheduler-rl"
    assert queued_sample.hpt_route.group_uid == "uid_sample_scheduler_rl"
    assert isinstance(queued_sample.full_batch, DataProto)
    assert queued_sample.full_batch.meta_info["metrics"] == [
        {"generate_sequences": 0.1, "tool_calls": 0.02},
        {"generate_sequences": 0.1, "tool_calls": 0.02},
        {"generate_sequences": 0.1, "tool_calls": 0.02},
        {"generate_sequences": 0.1, "tool_calls": 0.02},
    ]

    queue_client.read_index = 0
    batch = await _trainer_get_batch(config, _TinyChatTokenizer(), queue_client, required_samples=1)

    batch.check_consistency()
    assert len(batch) == 4
    assert batch.non_tensor_batch["uid"].tolist() == ["uid_sample_scheduler_rl"] * 4
    assert batch.non_tensor_batch["prompt_uid"].tolist() == ["p-scheduler-rl"] * 4
    assert batch.non_tensor_batch["processing_times"].tolist() == pytest.approx([0.1] * 4)
    assert batch.non_tensor_batch["tool_calls_times"].tolist() == pytest.approx([0.02] * 4)
    assert batch.non_tensor_batch["min_global_steps"].tolist() == [100, 101, 102, 103]
    assert batch.non_tensor_batch["max_global_steps"].tolist() == [200, 201, 202, 203]
    assert batch.batch["hpt_is_sft"].tolist() == [False] * 4
    assert batch.batch["hpt_seq_weight"].tolist() == pytest.approx([0.25] * 4)
    assert batch.batch["hpt_loss_denominator"].tolist() == pytest.approx([1.0] * 4)


@pytest.mark.asyncio
async def test_hpt_rollouter_queue_trainer_integration_routes_mixed_rl_sft_and_missing_tau(tmp_path):
    tau_path = _write_tau_dataset(tmp_path, ["p-sft"])
    config = _config(tau_path, gamma=0.25, beta=0.7)
    queue_client = _PickledQueueClient()
    rollouter = _make_rollouter(
        config,
        {
            "p-rl": _generated_dataproto(scores=[1.0, 0.5, 1.0, 0.0], min_step=10, max_step=11),
            "p-sft": _generated_dataproto(scores=[0.0, 0.0, 0.0, 0.0], min_step=12, max_step=12),
            "p-missing": _generated_dataproto(scores=[0.0, 0.0, 0.0, 0.0], min_step=14, max_step=16),
        },
        queue_client,
    )

    await rollouter._process_single_sample_streaming(_source_sample("p-rl", "sample_rl", config))
    await rollouter._process_single_sample_streaming(_source_sample("p-sft", "sample_sft", config))
    await rollouter._process_single_sample_streaming(_source_sample("p-missing", "sample_missing", config))

    assert rollouter.total_generated_samples == 3
    assert rollouter.hpt_rollout_gate.statistics() == {
        "hpt/num_sft_routed": 1,
        "hpt/num_rl_routed": 2,
        "hpt/missing_tau_count": 1,
    }
    queued_samples = [ray.cloudpickle.loads(payload) for payload in queue_client.payloads]
    assert [sample.hpt_route.is_sft for sample in queued_samples] == [False, True, False]
    assert [sample.hpt_route.missing_tau for sample in queued_samples] == [False, False, True]
    assert isinstance(queued_samples[1].full_batch, HptSftPayload)

    queue_client.read_index = 0
    batch = await _trainer_get_batch(config, _TinyChatTokenizer(), queue_client, required_samples=3)

    batch.check_consistency()
    assert len(batch) == 9
    assert batch.non_tensor_batch["uid"].tolist() == [
        "uid_sample_rl",
        "uid_sample_rl",
        "uid_sample_rl",
        "uid_sample_rl",
        "sft_uid_sample_sft",
        "uid_sample_missing",
        "uid_sample_missing",
        "uid_sample_missing",
        "uid_sample_missing",
    ]
    assert batch.non_tensor_batch["prompt_uid"].tolist() == [
        "p-rl",
        "p-rl",
        "p-rl",
        "p-rl",
        "p-sft",
        "p-missing",
        "p-missing",
        "p-missing",
        "p-missing",
    ]
    assert batch.non_tensor_batch["hpt_missing_tau"].tolist() == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        True,
    ]
    assert batch.non_tensor_batch["hpt_group_uid"].tolist()[4] == "uid_sample_sft"
    assert batch.batch["hpt_is_sft"].tolist() == [False, False, False, False, True, False, False, False, False]
    assert batch.batch["hpt_seq_weight"].tolist() == pytest.approx([0.25] * 4 + [1.0] + [0.25] * 4)
    assert batch.batch["hpt_loss_denominator"].tolist() == pytest.approx([3.0] * 9)
    assert batch.batch["hpt_length_divisor"].tolist() == pytest.approx([32.0] * 4 + [4.0] + [32.0] * 4)
    assert torch.count_nonzero(batch.batch["rollout_log_probs"][4]).item() == 0
    assert math.isclose(float(batch.batch["rm_scores"][4].sum().item()), 0.7, rel_tol=1e-6)
    assert batch.non_tensor_batch["min_global_steps"].tolist() == [10, 10, 10, 10, 0, 14, 14, 14, 14]
    assert batch.non_tensor_batch["max_global_steps"].tolist() == [11, 11, 11, 11, 0, 16, 16, 16, 16]
    assert "fully_async/total_wait_time" in batch.meta_info


@pytest.mark.asyncio
async def test_hpt_integration_materializes_deferred_rl_payload_with_sft_payload(tmp_path):
    tau_path = _write_tau_dataset(tmp_path, ["p-sft"])
    config = _config(tau_path, gamma=0.25, beta=0.7)
    gate = build_hpt_rollout_gate(config)
    queue_client = _PickledQueueClient()

    deferred_sample = _source_sample("p-deferred", "sample_deferred", config)
    gate.route_rollout_sample(
        deferred_sample,
        source_batch=deferred_sample.full_batch,
        generated_batch=_generated_deferred([1.0, 1.0, 0.5, 0.0], min_step=20, max_step=22),
        group_uid="uid_sample_deferred",
    )
    sft_sample = _source_sample("p-sft", "sample_sft", config)
    gate.route_rollout_sample(
        sft_sample,
        source_batch=sft_sample.full_batch,
        generated_batch=_generated_dataproto(scores=[0.0, 0.0, 0.0, 0.0], min_step=25, max_step=25),
        group_uid="uid_sample_sft",
    )
    await queue_client.put_sample(ray.cloudpickle.dumps(deferred_sample))
    await queue_client.put_sample(ray.cloudpickle.dumps(sft_sample))

    batch = await _trainer_get_batch(config, _TinyChatTokenizer(), queue_client, required_samples=2)

    batch.check_consistency()
    assert len(batch) == 5
    assert batch.non_tensor_batch["uid"].tolist() == [
        "uid_sample_deferred",
        "uid_sample_deferred",
        "uid_sample_deferred",
        "uid_sample_deferred",
        "sft_uid_sample_sft",
    ]
    assert batch.batch["hpt_is_sft"].tolist() == [False, False, False, False, True]
    assert batch.batch["hpt_seq_weight"].tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25, 1.0])
    assert batch.batch["hpt_loss_denominator"].tolist() == pytest.approx([2.0] * 5)
    assert torch.allclose(
        batch.batch["rollout_log_probs"][:4, :3],
        torch.tensor([[-0.1, -0.2, -0.3]] * 4, dtype=torch.float32),
    )
    assert batch.batch["rm_scores"][:4].sum(dim=-1).tolist() == pytest.approx([0.2, 0.3, 0.4, 0.5])
    assert batch.non_tensor_batch["min_global_steps"].tolist() == [20, 20, 20, 20, 0]
    assert batch.non_tensor_batch["max_global_steps"].tolist() == [22, 22, 22, 22, 0]


@pytest.mark.asyncio
async def test_qwen37_mixed_smoke_parquet_subset_replays_through_hpt_offline_path():
    if not _QWEN37_MIXED_SMOKE_TRAIN_PARQUET.exists():
        pytest.skip(f"Qwen3.7 tau smoke parquet not found: {_QWEN37_MIXED_SMOKE_TRAIN_PARQUET}")

    config = _config(str(_QWEN37_MIXED_SMOKE_TRAIN_PARQUET), gamma=1.0, beta=1.0)
    config.actor_rollout_ref.rollout.prompt_length = 4096
    config.actor_rollout_ref.rollout.response_length = 2048
    all_source_samples = _source_samples_from_parquet(_QWEN37_MIXED_SMOKE_TRAIN_PARQUET, config)
    samples_by_prompt_uid = {
        str(sample.full_batch.non_tensor_batch["prompt_uid"][0]): sample for sample in all_source_samples
    }
    missing_fixture_uids = [
        prompt_uid for prompt_uid in _QWEN37_MIXED_SMOKE_PROMPT_UIDS if prompt_uid not in samples_by_prompt_uid
    ]
    assert missing_fixture_uids == []
    source_samples = [samples_by_prompt_uid[prompt_uid] for prompt_uid in _QWEN37_MIXED_SMOKE_PROMPT_UIDS]

    assert [sample.full_batch.non_tensor_batch["prompt_uid"][0] for sample in source_samples] == [
        "tau_smoke_spreadsheet_bold_header_1_2",
        "qwen37_tau_missing:spreadsheet_annual_change_rate_1_2",
        "tau_smoke_spreadsheet_calculate_product_prices_1_2",
        "qwen37_tau_missing:spreadsheet_bgcolor_column_1_2",
    ]
    assert all(len(sample.full_batch) == 4 for sample in source_samples)

    queue_client = _PickledQueueClient()
    generated_by_prompt_uid = {
        sample.full_batch.non_tensor_batch["prompt_uid"][0]: _generated_dataproto(
            scores=[0.0, 0.0, 0.0, 0.0],
            min_step=30 + idx,
            max_step=30 + idx,
        )
        for idx, sample in enumerate(source_samples)
    }
    rollouter = _make_rollouter(config, generated_by_prompt_uid, queue_client)

    for sample in source_samples:
        await rollouter._process_single_sample_streaming(sample)

    assert rollouter.hpt_rollout_gate.statistics() == {
        "hpt/num_sft_routed": 2,
        "hpt/num_rl_routed": 2,
        "hpt/missing_tau_count": 2,
    }

    queued_samples = [ray.cloudpickle.loads(payload) for payload in queue_client.payloads]
    assert [sample.hpt_route.is_sft for sample in queued_samples] == [True, False, True, False]
    assert [sample.hpt_route.missing_tau for sample in queued_samples] == [False, True, False, True]
    assert isinstance(queued_samples[0].full_batch, HptSftPayload)
    assert isinstance(queued_samples[1].full_batch, DataProto)
    assert isinstance(queued_samples[2].full_batch, HptSftPayload)
    assert isinstance(queued_samples[3].full_batch, DataProto)

    queue_client.read_index = 0
    batch = await _trainer_get_batch(config, _TinyChatTokenizer(), queue_client, required_samples=4)

    batch.check_consistency()
    assert len(batch) == 10
    assert batch.batch["hpt_is_sft"].tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert batch.non_tensor_batch["prompt_uid"].tolist() == [
        "tau_smoke_spreadsheet_bold_header_1_2",
        "qwen37_tau_missing:spreadsheet_annual_change_rate_1_2",
        "qwen37_tau_missing:spreadsheet_annual_change_rate_1_2",
        "qwen37_tau_missing:spreadsheet_annual_change_rate_1_2",
        "qwen37_tau_missing:spreadsheet_annual_change_rate_1_2",
        "tau_smoke_spreadsheet_calculate_product_prices_1_2",
        "qwen37_tau_missing:spreadsheet_bgcolor_column_1_2",
        "qwen37_tau_missing:spreadsheet_bgcolor_column_1_2",
        "qwen37_tau_missing:spreadsheet_bgcolor_column_1_2",
        "qwen37_tau_missing:spreadsheet_bgcolor_column_1_2",
    ]
    assert batch.non_tensor_batch["hpt_missing_tau"].tolist() == [
        False,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert batch.non_tensor_batch["uid"].tolist() == [
        "sft_uid_tau_smoke_spreadsheet_bold_header_1_2",
        "uid_qwen37_tau_missing_spreadsheet_annual_change_rate_1_2",
        "uid_qwen37_tau_missing_spreadsheet_annual_change_rate_1_2",
        "uid_qwen37_tau_missing_spreadsheet_annual_change_rate_1_2",
        "uid_qwen37_tau_missing_spreadsheet_annual_change_rate_1_2",
        "sft_uid_tau_smoke_spreadsheet_calculate_product_prices_1_2",
        "uid_qwen37_tau_missing_spreadsheet_bgcolor_column_1_2",
        "uid_qwen37_tau_missing_spreadsheet_bgcolor_column_1_2",
        "uid_qwen37_tau_missing_spreadsheet_bgcolor_column_1_2",
        "uid_qwen37_tau_missing_spreadsheet_bgcolor_column_1_2",
    ]
    assert batch.batch["hpt_seq_weight"].tolist() == pytest.approx(
        [1.0, 0.25, 0.25, 0.25, 0.25, 1.0, 0.25, 0.25, 0.25, 0.25]
    )
    assert batch.batch["hpt_loss_denominator"].tolist() == pytest.approx([4.0] * 10)
    assert torch.count_nonzero(batch.batch["rollout_log_probs"][0]).item() == 0
    assert torch.count_nonzero(batch.batch["rollout_log_probs"][5]).item() == 0
    assert batch.batch["rm_scores"][[0, 5]].sum(dim=-1).tolist() == pytest.approx([1.0, 1.0])
    assert batch.batch["rm_scores"][1:5].sum(dim=-1).tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert batch.batch["rm_scores"][6:10].sum(dim=-1).tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
