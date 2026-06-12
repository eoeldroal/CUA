from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import pytest
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from verl.experimental.reward_loop.reward_loop import RewardLoopWorker
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as AsyncNaiveRewardManager
from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.reward import load_reward_manager
from verl.workers.reward_manager.naive import NaiveRewardManager as WorkerNaiveRewardManager

from WebOSWorld.search_r1_like import reward_fn_search_r1 as reward_mod


ROOT = Path(__file__).resolve().parents[2]


class _FakeRewardManager:
    def __init__(self, *, delay_seconds: float = 0.01):
        self.delay_seconds = delay_seconds
        self.active = 0
        self.max_active = 0

    async def run_single(self, data):
        assert len(data) == 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(self.delay_seconds)
        self.active -= 1
        return {"reward_score": 1.0, "reward_extra_info": {"acc": 1.0}}


def _make_minimal_batch(size: int) -> DataProto:
    return DataProto.from_dict(
        tensors={
            "responses": torch.ones((size, 2), dtype=torch.long),
            "attention_mask": torch.ones((size, 2), dtype=torch.long),
        },
        non_tensors={},
    )


def _make_reward_item_batch() -> DataProto:
    batch = DataProto.from_dict(
        tensors={
            "prompts": torch.tensor([[11, 12, 0]], dtype=torch.long),
            "responses": torch.tensor([[21, 22]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long),
        },
        non_tensors={
            "data_source": ["searchR1_nq"],
            "reward_model": [{"ground_truth": {"target": ["Paris"]}}],
            "extra_info": [{"question": "What is the capital of France?"}],
        },
        meta_info={"validate": True},
    )
    return batch


def _make_reward_manager_config(*, env_file: Path, provider: str = "openai") -> OmegaConf:
    reward_kwargs = {
        "scoring_mode": "llm_judge",
        "validation_scoring_mode": "em",
        "dotenv_path": str(env_file),
    }
    if provider == "openai":
        reward_kwargs["llm_judge_provider"] = "openai"
        reward_kwargs["llm_judge_model"] = "gpt-4o-mini"
    return OmegaConf.create(
        {
            "reward": {
                "reward_manager": {"name": "naive", "source": "register"},
                "custom_reward_function": {
                    "path": str(ROOT / "WebOSWorld/search_r1_like/reward_fn_search_r1.py"),
                    "name": "compute_score",
                    "reward_kwargs": reward_kwargs,
                },
            }
        }
    )


def test_search_r1_general_llm_judge_concurrency_cap_applies_to_compute_score_batch():
    worker = RewardLoopWorker.__new__(RewardLoopWorker)
    worker.config = OmegaConf.create(
        {
            "reward": {
                "num_workers": 2,
                "reward_model": {"enable": False},
                "custom_reward_function": {
                    "path": "/tmp/fake_reward.py",
                    "reward_kwargs": {
                        "scoring_mode": "llm_judge",
                        "llm_judge_max_concurrency": 128,
                    },
                },
            }
        }
    )
    worker.reward_manager = _FakeRewardManager()

    batch = _make_minimal_batch(200)
    outputs = asyncio.run(worker.compute_score_batch(batch))

    assert len(outputs) == 200
    assert worker.reward_manager.max_active == 64
    assert all(item["reward_score"] == 1.0 for item in outputs)


@pytest.mark.asyncio
async def test_async_reward_manager_passes_validate_flag_into_compute_score():
    seen: list[dict] = []

    async def _compute_score(**kwargs):
        seen.append(kwargs)
        return 1.0

    manager = AsyncNaiveRewardManager(
        config=OmegaConf.create({}),
        tokenizer=SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "<answer>Paris</answer>"),
        compute_score=_compute_score,
    )
    manager.loop = asyncio.get_running_loop()

    batch = _make_reward_item_batch()
    result = await manager.run_single(batch)

    assert result["reward_score"] == 1.0
    assert seen[0]["extra_info"]["validate"] is True


def test_worker_reward_manager_passes_validate_flag_into_compute_score():
    seen: list[dict] = []

    def _compute_score(**kwargs):
        seen.append(kwargs)
        return 1.0

    manager = WorkerNaiveRewardManager(
        tokenizer=SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "<answer>Paris</answer>"),
        num_examine=0,
        compute_score=_compute_score,
    )

    batch = _make_reward_item_batch()
    result = manager(batch, return_dict=True)

    assert float(result["reward_tensor"][0, 1]) == 1.0
    assert seen[0]["extra_info"]["validate"] is True


class _FakeResponsesAPI:
    def __init__(self, requests, response_obj):
        self.requests = requests
        self.response_obj = response_obj

    async def parse(self, **request):
        self.requests.append(request)
        return self.response_obj


class _FakeAsyncOpenAIClient:
    def __init__(self, *, requests, response_obj, **kwargs):
        self.requests = requests
        self.kwargs = kwargs
        self.response_obj = response_obj
        self.responses = _FakeResponsesAPI(self.requests, self.response_obj)

    def with_options(self, *, timeout):
        next_kwargs = dict(self.kwargs)
        next_kwargs["timeout"] = timeout
        return _FakeAsyncOpenAIClient(
            requests=self.requests,
            response_obj=self.response_obj,
            **next_kwargs,
        )


@pytest.mark.asyncio
async def test_load_reward_manager_actual_path_validation_uses_em_without_judge(monkeypatch, tmp_path: Path):
    def _fail_async_openai(**kwargs):
        raise AssertionError("validation_scoring_mode=em should bypass OpenAI judge in loaded reward manager path")

    monkeypatch.setattr("openai.AsyncOpenAI", _fail_async_openai)
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")

    config = _make_reward_manager_config(env_file=env_file)
    manager = load_reward_manager(
        config,
        tokenizer=SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "<answer>Paris</answer>"),
    )
    manager.loop = asyncio.get_running_loop()

    batch = _make_reward_item_batch()
    result = await manager.run_single(batch)

    assert result["reward_score"] == 1.0
    assert result["reward_extra_info"]["acc"] == 1.0


@pytest.mark.asyncio
async def test_load_reward_manager_actual_path_training_uses_llm_judge(monkeypatch, tmp_path: Path):
    requests = []

    def _fake_async_openai(**kwargs):
        return _FakeAsyncOpenAIClient(
            requests=requests,
            response_obj=SimpleNamespace(
                output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", parsed=reward_mod._JudgeVerdict(correct=True, reason="ok"))])],
                output_parsed=reward_mod._JudgeVerdict(correct=True, reason="ok"),
            ),
            **kwargs,
        )

    monkeypatch.setattr("openai.AsyncOpenAI", _fake_async_openai)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")

    config = _make_reward_manager_config(env_file=env_file)
    manager = load_reward_manager(
        config,
        tokenizer=SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "<answer>Paris</answer>"),
    )
    manager.loop = asyncio.get_running_loop()

    batch = _make_reward_item_batch()
    batch.meta_info["validate"] = False
    result = await manager.run_single(batch)

    assert result["reward_score"] == 1.0
    assert requests
    assert requests[0]["model"] == "gpt-4o-mini"
    assert requests[0]["text_format"].__name__ == reward_mod._JudgeVerdict.__name__


@pytest.mark.asyncio
async def test_agent_loop_streaming_reward_preserves_validate_flag():
    seen: list[dict] = []

    class _FakeRemoteMethod:
        async def remote(self, data: DataProto):
            seen.append(dict(data.meta_info))
            return {"reward_score": 1.0, "reward_extra_info": {"acc": 1.0}}

    class _FakeRewardWorkerHandle:
        def __init__(self):
            self.compute_score = _FakeRemoteMethod()

    worker = AgentLoopWorker.__new__(AgentLoopWorker)
    worker.reward_loop_worker_handles = [_FakeRewardWorkerHandle()]

    output = SimpleNamespace(
        reward_score=None,
        extra_fields={},
        num_turns=1,
        metrics=SimpleNamespace(compute_score=None),
    )
    await worker._compute_score(
        output,
        prompts=torch.tensor([[11, 12]], dtype=torch.long),
        responses=torch.tensor([[21, 22]], dtype=torch.long),
        attention_mask=torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
        input_ids=torch.tensor([[11, 12, 21, 22]], dtype=torch.long),
        position_ids=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        kwargs={"data_source": "searchR1_nq", "reward_model": {"ground_truth": {"target": ["Paris"]}}},
        validate=True,
    )

    assert seen == [{"validate": True}]
    assert output.reward_score == 1.0


def test_validation_path_marks_generated_batch_before_reward_compute():
    class _FakeTokenizer:
        eos_token_id = 151645
        pad_token_id = 151643

        @staticmethod
        def decode(ids, skip_special_tokens=True):
            values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            return " ".join(str(v) for v in values)

    class _FakeAsyncRolloutManager:
        def generate_sequences(self, batch: DataProto) -> DataProto:
            # Simulate the agent loop dropping validation metadata.
            return DataProto.from_dict(
                tensors={
                    "responses": torch.tensor([[31, 32]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
                },
                non_tensors={},
                meta_info={},
            )

    class _FakeCheckpointManager:
        @staticmethod
        def sleep_replicas():
            return None

        @staticmethod
        def update_weights(global_steps):
            return None

    test_data = {
        "prompts": torch.tensor([[11, 12]], dtype=torch.long),
        "data_source": np.array(["searchR1_nq"], dtype=object),
        "reward_model": np.array([{"ground_truth": {"target": ["Paris"]}}], dtype=object),
        "extra_info": np.array([{"question": "What is the capital of France?"}], dtype=object),
        "uid": np.array(["uid-1"], dtype=object),
        "agent_name": np.array(["tool_agent"], dtype=object),
    }

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "val_kwargs": {"n": 1, "do_sample": True},
                    "agent": {"num_workers": 1, "default_agent_loop": "tool_agent"},
                }
            },
            "trainer": {},
        }
    )

    seen = {}

    def _compute_reward_colocate(batch: DataProto):
        seen["validate"] = batch.meta_info.get("validate")
        seen["global_steps"] = batch.meta_info.get("global_steps")
        return DataProto.from_dict(
            tensors={"rm_scores": torch.tensor([[0.0, 1.0]], dtype=torch.float32)},
            non_tensors={},
            meta_info={"reward_extra_keys": []},
        )

    fake_trainer = SimpleNamespace(
        val_dataloader=[test_data],
        tokenizer=_FakeTokenizer(),
        config=config,
        use_rm=False,
        reward_loop_manager=SimpleNamespace(reward_loop_worker_handles=None),
        checkpoint_manager=_FakeCheckpointManager(),
        async_rollout_manager=_FakeAsyncRolloutManager(),
        global_steps=0,
        _compute_reward_colocate=_compute_reward_colocate,
        _get_gen_batch=lambda batch: RayPPOTrainer._get_gen_batch(None, batch),
        _maybe_log_val_generations=lambda **kwargs: None,
        _dump_generations=lambda **kwargs: None,
        _val_metrics_update=lambda data_sources, sample_uids, reward_extra_infos_dict, sample_turns: {
            "reward": reward_extra_infos_dict["reward"]
        },
    )

    result = RayPPOTrainer._validate(fake_trainer)

    assert seen["validate"] is True
    assert seen["global_steps"] == 0
    assert result["reward"] == [1.0]
