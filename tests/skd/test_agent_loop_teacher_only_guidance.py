from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import ray
import torch
from omegaconf import OmegaConf
from PIL import Image

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.experimental.agent_loop.teacher_prompt import (
    TeacherLogprobRequestContract,
    TeacherLogprobRequestMetadata,
    TeacherLogprobRows,
    load_teacher_system_prompt,
)
from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager
from verl.protocol import DataProto
from verl.utils.model import compute_position_id_with_mask
from verl.workers.config.distillation import DistillationConfig, DistillationLossConfig, DistillationTeacherModelConfig
from verl.workers.config.rollout import RolloutConfig
from tests.experimental.agent_loop.test_agent_loop_extra_fields_schema_on_cpu import _FakeTokenizer


class _FakeToolAgentLoop:
    def __init__(self, teacher_prompt_ids: list[int]):
        self.teacher_prompt_ids = teacher_prompt_ids
        self.calls: list[dict] = []

    def get_active_tool_schemas(self, extra_info=None):
        del extra_info
        return [{"type": "function", "function": {"name": "image_zoom_in_tool"}}]

    async def apply_chat_template(self, messages, tools=None, images=None, videos=None):
        self.calls.append(
            {
                "messages": deepcopy(messages),
                "tools": deepcopy(tools),
                "images": images,
                "videos": videos,
            }
        )
        return list(self.teacher_prompt_ids)


class _FakeTeacherServerManager:
    def __init__(self, *, max_model_len: int):
        self.max_model_len = max_model_len
        self.calls: list[dict] = []

    def max_model_len_for_routing_key(self, routing_key=None):
        del routing_key
        return self.max_model_len

    async def compute_teacher_logprobs_single(self, **kwargs):
        self.calls.append(kwargs)
        response_len = kwargs.get("expected_logprob_rows")
        if response_len is None:
            response_len = len(kwargs["sequence_ids"])
        ids = [[11 + idx, 111 + idx] for idx in range(response_len)]
        logprobs = [[-(idx + 1.0), -(idx + 1.1)] for idx in range(response_len)]
        return torch.tensor(ids, dtype=torch.int32), torch.tensor(logprobs)


class _TeacherOnlyGenerateWorker(AgentLoopWorker):
    reward_loop_worker_handles = None
    processor = None

    def __init__(self, *, teacher_prompt_ids: list[int]):
        self.config = OmegaConf.create(
            {
                "distillation": {
                    "enabled": True,
                    "teacher_key": "data_source",
                    "distillation_loss": {
                        "loss_mode": "forward_kl_topk",
                        "topk": 2,
                        "loss_settings": {"use_topk": True},
                    },
                    "teacher_models": {"teacher_model": {"model_path": "fake", "num_replicas": 1, "inference": {}}},
                    "skd": {"teacher_system_prompt_path": "/tmp/fake_teacher_prompt.txt"},
                },
                "actor_rollout_ref": {
                    "rollout": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "top_k": 50,
                        "repetition_penalty": 1.0,
                        "calculate_log_probs": False,
                        "prompt_length": 4,
                        "response_length": 6,
                        "agent": {"default_agent_loop": "tool_agent"},
                        "val_kwargs": {"temperature": 0.0, "top_p": 1.0, "top_k": -1},
                    },
                    "model": {},
                },
            }
        )
        self.rollout_config = OmegaConf.create(
            {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 50,
                "repetition_penalty": 1.0,
                "calculate_log_probs": False,
                "prompt_length": 4,
                "response_length": 6,
                "agent": {"default_agent_loop": "tool_agent"},
                "val_kwargs": {"temperature": 0.0, "top_p": 1.0, "top_k": -1},
            }
        )
        self.distillation_enabled = True
        self.teacher_key = "data_source"
        self.teacher_system_prompt = "Teacher-only guidance."
        self.teacher_fewshot_messages = []
        self.teacher_fewshot_images = None
        self.teacher_server_manager = _FakeTeacherServerManager(max_model_len=64)
        self.tokenizer = _FakeTokenizer()
        self.tokenizer.pad_token_id = 0
        self._fake_loop = _FakeToolAgentLoop(teacher_prompt_ids)

    async def _run_raw_agent_loop(self, sampling_params, trajectory, *, agent_name: str, trace: bool = True, **kwargs):
        del sampling_params, trajectory, trace
        assert agent_name == "tool_agent"
        return AgentLoopOutput(
            prompt_ids=[101, 102],
            response_ids=[11, 12, 13],
            response_mask=[1, 1, 1],
            metrics=AgentLoopMetrics(),
            multi_modal_data={},
            extra_fields={},
            num_turns=2,
        )

    def _get_or_create_agent_loop(self, agent_name: str):
        assert agent_name == "tool_agent"
        return self._fake_loop


class _RuntimeTeacherOnlyGenerateWorker(_TeacherOnlyGenerateWorker):
    def __init__(
        self,
        *,
        teacher_prompt_ids: list[int],
        teacher_server_manager: AsyncTeacherLLMServerManager,
        processor=None,
        multi_modal_data: dict | None = None,
    ):
        super().__init__(teacher_prompt_ids=teacher_prompt_ids)
        self.teacher_server_manager = teacher_server_manager
        self.processor = processor
        self._runtime_multi_modal_data = multi_modal_data or {}

    async def _run_raw_agent_loop(self, sampling_params, trajectory, *, agent_name: str, trace: bool = True, **kwargs):
        del sampling_params, trajectory, trace, kwargs
        assert agent_name == "tool_agent"
        return AgentLoopOutput(
            prompt_ids=[101, 102],
            response_ids=[11, 12, 13],
            response_mask=[1, 1, 1],
            metrics=AgentLoopMetrics(),
            multi_modal_data=dict(self._runtime_multi_modal_data),
            extra_fields={},
            num_turns=2,
        )


@ray.remote
class _TeacherOnlyFakeLoadBalancer:
    def __init__(self, server_id: str = "server-0"):
        self.server_id = server_id
        self.acquire_calls: list[dict] = []
        self.release_calls: list[dict] = []

    async def acquire_server(self, request_id: str):
        self.acquire_calls.append({"request_id": request_id})
        return self.server_id

    def release_server(self, server_id: str):
        self.release_calls.append({"server_id": server_id})

    async def bind_request_to_server(self, request_id: str, server_id: str):
        self.acquire_calls.append({"bind_request_id": request_id, "server_id": server_id})

    async def release_request_binding(self, request_id: str):
        self.release_calls.append({"release_request_id": request_id})


@ray.remote
class _TeacherOnlyFakeServerActor:
    def __init__(self):
        self.calls: list[dict] = []

    async def generate(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, object],
        image_data=None,
        video_data=None,
        request_contract_proto=None,
    ):
        contract = None
        if request_contract_proto is not None:
            contract = TeacherLogprobRequestMetadata.from_dataproto(request_contract_proto)
        expected_rows = int(sampling_params.get("prompt_logprobs_expected_len", len(prompt_ids)))
        rows = [[41 + idx, 141 + idx] for idx in range(expected_rows)]
        logprobs = [[-(idx + 1.0), -(idx + 1.1)] for idx in range(expected_rows)]
        self.calls.append(
            {
                "request_id": request_id,
                "prompt_ids": list(prompt_ids),
                "sampling_params": dict(sampling_params),
                "image_data": image_data,
                "video_data": video_data,
                "request_contract_proto": request_contract_proto,
                "contract": contract.model_dump(mode="python") if contract is not None else None,
            }
        )
        return SimpleNamespace(
            token_ids=[],
            log_probs=[],
            num_preempted=0,
            stop_reason="completed",
            extra_fields={"prompt_ids": rows, "prompt_logprobs": logprobs},
        )

    def get_calls(self):
        return list(self.calls)


class _FakeQwen2VLImageProcessor:
    image_token_id = 303


class _FakeQwen2VLProcessor:
    image_token_id = 303
    video_token_id = 304
    image_processor = _FakeQwen2VLImageProcessor()

    class _BatchFeature(dict):
        def convert_to_tensors(self, tensor_type):
            del tensor_type
            return self

    def __call__(self, *, text, images=None, videos=None, video_metadata=None, return_tensors="pt", do_sample_frames=False):
        del text, images, videos, video_metadata, return_tensors, do_sample_frames
        return self._BatchFeature()

    def get_rope_index(self, *, input_ids, attention_mask, **kwargs):
        del kwargs
        base = compute_position_id_with_mask(attention_mask).squeeze(0)
        vision = torch.stack([base, base, base], dim=0).unsqueeze(1)
        return vision, None


def _make_real_teacher_manager(*, max_model_len: int = 64) -> tuple[AsyncTeacherLLMServerManager, object]:
    inference = RolloutConfig(
        name="sglang",
        max_model_len=max_model_len,
        temperature=1.0,
        prompt_length=16,
        response_length=8,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
    )
    config = SimpleNamespace(
        distillation=DistillationConfig(
            enabled=True,
            n_gpus_per_node=1,
            nnodes=1,
            teacher_key="data_source",
            teacher_models={
                "teacher_model": DistillationTeacherModelConfig(
                    key="default",
                    model_path="fake",
                    num_replicas=1,
                    inference=inference,
                )
            },
            distillation_loss=DistillationLossConfig(
                topk=2,
                loss_settings={"use_topk": True},
            ),
        )
    )
    server = _TeacherOnlyFakeServerActor.remote()
    load_balancer = _TeacherOnlyFakeLoadBalancer.remote("server-0")
    manager = AsyncTeacherLLMServerManager(
        config=config,
        servers={"default": [("server-0", server)]},
        load_balancer_handle={"default": load_balancer},
    )
    return manager, server


def _make_worker(*, fake_loop: _FakeToolAgentLoop, teacher_manager: _FakeTeacherServerManager) -> AgentLoopWorker:
    worker = object.__new__(AgentLoopWorker)
    worker.distillation_enabled = True
    worker.teacher_key = "data_source"
    worker.teacher_system_prompt = "Teacher-only guidance."
    worker.teacher_fewshot_messages = []
    worker.teacher_fewshot_images = None
    worker.processor = None
    worker.teacher_server_manager = teacher_manager
    worker._get_or_create_agent_loop = lambda agent_name: fake_loop
    return worker


def _make_output() -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11, 12, 13],
        response_mask=[1, 1, 1],
        metrics=AgentLoopMetrics(),
        multi_modal_data={},
        extra_fields={},
    )


def test_on_policy_teacher_only_guidance_uses_teacher_prompt_and_response_only_alignment():
    fake_loop = _FakeToolAgentLoop([201, 202, 203, 204])
    teacher_manager = _FakeTeacherServerManager(max_model_len=64)
    worker = _make_worker(fake_loop=fake_loop, teacher_manager=teacher_manager)
    output = _make_output()
    sample_kwargs = {
        "agent_name": "tool_agent",
        "data_source": "default",
        "extra_info": {},
        "raw_prompt": [
            {"role": "system", "content": [{"type": "text", "text": "Base system."}]},
            {"role": "user", "content": "Question body."},
        ],
    }

    asyncio.run(
        worker._compute_teacher_logprobs(
            output,
            prompt_ids=output.prompt_ids,
            response_ids=output.response_ids,
            validate=False,
            sample_kwargs=sample_kwargs,
        )
    )

    assert len(fake_loop.calls) == 1
    system_content = fake_loop.calls[0]["messages"][0]["content"]
    assert isinstance(system_content, list)
    assert system_content[-1]["text"].endswith("Teacher-only guidance.")

    assert len(teacher_manager.calls) == 1
    teacher_call = teacher_manager.calls[0]
    assert teacher_call["sequence_ids"] == [201, 202, 203, 204, 11, 12, 13]
    assert teacher_call["logprob_start_len"] == 3
    assert teacher_call["expected_logprob_rows"] == 3
    assert teacher_call["expected_mm_prefix_surplus"] == 0
    restored_contract = TeacherLogprobRequestMetadata.from_dataproto(teacher_call["request_contract_proto"])
    assert restored_contract.logical_prompt_length == 4
    assert restored_contract.server_prompt_length == 4
    assert restored_contract.response_length == 3

    assert torch.equal(
        output.extra_fields["teacher_ids"],
        torch.tensor(
            [
                [0, 0],
                [11, 111],
                [12, 112],
                [13, 113],
                [0, 0],
            ],
            dtype=torch.int32,
        ),
    )
    assert torch.allclose(
        output.extra_fields["teacher_logprobs"],
        torch.tensor(
            [
                [0.0, 0.0],
                [-1.0, -1.1],
                [-2.0, -2.1],
                [-3.0, -3.1],
                [0.0, 0.0],
            ]
        ),
    )


def test_on_policy_teacher_only_guidance_rejects_teacher_context_overflow():
    fake_loop = _FakeToolAgentLoop([201, 202, 203, 204])
    teacher_manager = _FakeTeacherServerManager(max_model_len=4)
    worker = _make_worker(fake_loop=fake_loop, teacher_manager=teacher_manager)
    output = _make_output()
    sample_kwargs = {
        "agent_name": "tool_agent",
        "data_source": "default",
        "extra_info": {},
        "raw_prompt": [
            {"role": "system", "content": "Base system."},
            {"role": "user", "content": "Question body."},
        ],
    }

    with pytest.raises(ValueError, match="exceeds teacher context budget"):
        asyncio.run(
            worker._compute_teacher_logprobs(
                output,
                prompt_ids=output.prompt_ids,
                response_ids=output.response_ids,
                validate=False,
                sample_kwargs=sample_kwargs,
            )
        )


def test_teacher_logprob_request_contract_rejects_inconsistent_lengths():
    with pytest.raises(ValueError, match="expected_logprob_rows must equal response_length"):
        TeacherLogprobRequestContract(
            sequence_ids=[1, 2, 3, 4],
            logprob_start_len=2,
            expected_logprob_rows=2,
            expected_mm_prefix_surplus=0,
            multi_modal_data={},
            logical_prompt_length=3,
            server_prompt_length=3,
            response_length=1,
        )


def test_teacher_logprob_request_contract_roundtrips_through_dataproto():
    contract = TeacherLogprobRequestContract(
        sequence_ids=[201, 202, 203, 204, 11, 12, 13],
        logprob_start_len=10,
        expected_logprob_rows=3,
        expected_mm_prefix_surplus=7,
        logical_prompt_length=11,
        server_prompt_length=4,
        response_length=3,
    )

    proto = contract.to_dataproto()
    assert isinstance(proto, DataProto)
    restored = TeacherLogprobRequestMetadata.from_dataproto(proto)
    assert restored.sequence_length == len(contract.sequence_ids)
    assert restored.server_prompt_length == contract.server_prompt_length
    assert restored.logical_prompt_length == contract.logical_prompt_length


def test_teacher_logprob_request_contract_runtime_regression_matches_prod_on_policy_multimodal_case():
    server_prompt_ids = list(range(1561))
    response_ids = list(range(1455))

    contract = TeacherLogprobRequestContract.from_prompt_views(
        server_prompt_ids=server_prompt_ids,
        logical_prompt_length=3261,
        response_ids=response_ids,
    )

    assert len(contract.sequence_ids) == 3016
    assert contract.server_prompt_length == 1561
    assert contract.response_length == 1455
    assert contract.expected_mm_prefix_surplus == 1700
    assert contract.logprob_start_len == 3260
    restored = TeacherLogprobRequestMetadata.from_dataproto(contract.to_dataproto())
    assert restored.sequence_length == 3016
    assert restored.logprob_start_len == 3260
    assert restored.expected_mm_prefix_surplus == 1700


def test_teacher_logprob_rows_rejects_mismatched_tensor_shapes():
    with pytest.raises(ValueError, match="ids/logprobs shapes must match"):
        TeacherLogprobRows(
            ids=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            logprobs=torch.tensor([[-1.0, -1.1]], dtype=torch.float32),
        )


def test_on_policy_teacher_logprobs_without_teacher_guidance_preserves_legacy_full_sequence_path():
    fake_loop = _FakeToolAgentLoop([201, 202, 203, 204])
    teacher_manager = _FakeTeacherServerManager(max_model_len=64)
    worker = _make_worker(fake_loop=fake_loop, teacher_manager=teacher_manager)
    worker.teacher_system_prompt = None
    worker.teacher_fewshot_messages = []
    output = _make_output()
    sample_kwargs = {
        "agent_name": "tool_agent",
        "data_source": "default",
        "extra_info": {},
        "raw_prompt": [{"role": "user", "content": "Question body."}],
    }

    asyncio.run(
        worker._compute_teacher_logprobs(
            output,
            prompt_ids=output.prompt_ids,
            response_ids=output.response_ids,
            validate=False,
            sample_kwargs=sample_kwargs,
        )
    )

    assert fake_loop.calls == []
    assert len(teacher_manager.calls) == 1
    teacher_call = teacher_manager.calls[0]
    assert teacher_call["sequence_ids"] == [101, 102, 11, 12, 13]
    assert "logprob_start_len" not in teacher_call
    assert "expected_logprob_rows" not in teacher_call
    assert "expected_mm_prefix_surplus" not in teacher_call


@pytest.mark.asyncio
async def test_generate_sequences_path_applies_teacher_only_guidance_end_to_end():
    worker = _TeacherOnlyGenerateWorker(teacher_prompt_ids=[201, 202, 203, 204])
    batch = DataProto.from_dict(
        non_tensors={
            "raw_prompt": np.array(
                [[{"role": "system", "content": [{"type": "text", "text": "Base system."}]}, {"role": "user", "content": "Question body."}]],
                dtype=object,
            ),
            "agent_name": np.array(["tool_agent"], dtype=object),
            "data_source": np.array(["default"], dtype=object),
            "extra_info": np.array([{}], dtype=object),
        },
        meta_info={"validate": False, "global_steps": 7},
    )

    result = await worker.generate_sequences(batch)

    assert result.batch["teacher_ids"].shape == result.batch["input_ids"].shape + torch.Size([2])
    assert result.batch["teacher_logprobs"].shape == result.batch["input_ids"].shape + torch.Size([2])
    prompt_width = result.batch["prompts"].shape[1]
    teacher_slice = result.batch["teacher_ids"][0, prompt_width - 1 : prompt_width + 2]
    assert teacher_slice.tolist() == [[11, 111], [12, 112], [13, 113]]
    assert len(worker._fake_loop.calls) == 1
    system_content = worker._fake_loop.calls[0]["messages"][0]["content"]
    assert isinstance(system_content, list)
    assert system_content[-1]["text"].endswith("Teacher-only guidance.")
    teacher_call = worker.teacher_server_manager.calls[0]
    assert teacher_call["sequence_ids"] == [201, 202, 203, 204, 11, 12, 13]
    assert teacher_call["expected_logprob_rows"] == 3


def test_generate_sequences_path_applies_teacher_only_guidance_through_real_teacher_manager():
    ray.shutdown()
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    try:
        teacher_manager, server = _make_real_teacher_manager(max_model_len=64)
        worker = _RuntimeTeacherOnlyGenerateWorker(
            teacher_prompt_ids=[201, 202, 203, 204],
            teacher_server_manager=teacher_manager,
        )
        batch = DataProto.from_dict(
            non_tensors={
                "raw_prompt": np.array(
                    [[{"role": "system", "content": [{"type": "text", "text": "Base system."}]}, {"role": "user", "content": "Question body."}]],
                    dtype=object,
                ),
                "agent_name": np.array(["tool_agent"], dtype=object),
                "data_source": np.array(["default"], dtype=object),
                "extra_info": np.array([{}], dtype=object),
            },
            meta_info={"validate": False, "global_steps": 7},
        )

        result = asyncio.run(worker.generate_sequences(batch))

        calls = ray.get(server.get_calls.remote())
        assert len(calls) == 1
        call = calls[0]
        assert call["prompt_ids"] == [201, 202, 203, 204, 11, 12, 13]
        assert call["sampling_params"]["prompt_logprobs_start_len"] == 3
        assert call["sampling_params"]["prompt_logprobs_expected_len"] == 3
        assert call["sampling_params"]["expected_mm_prefix_surplus"] == 0
        assert call["contract"]["logical_prompt_length"] == 4
        assert call["contract"]["server_prompt_length"] == 4
        assert call["contract"]["response_length"] == 3
        assert result.batch["teacher_ids"].shape == result.batch["input_ids"].shape + torch.Size([2])
    finally:
        ray.shutdown()


def test_generate_sequences_multimodal_teacher_only_guidance_through_real_teacher_manager():
    ray.shutdown()
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    try:
        teacher_manager, server = _make_real_teacher_manager(max_model_len=128)
        worker = _RuntimeTeacherOnlyGenerateWorker(
            teacher_prompt_ids=[201, 202, 303, 303, 303, 204],
            teacher_server_manager=teacher_manager,
            processor=_FakeQwen2VLProcessor(),
            multi_modal_data={"images": [Image.new("RGB", (4, 4), "red")]},
        )
        batch = DataProto.from_dict(
            non_tensors={
                "raw_prompt": np.array(
                    [[{"role": "system", "content": [{"type": "text", "text": "Base system."}]}, {"role": "user", "content": "Question body."}]],
                    dtype=object,
                ),
                "agent_name": np.array(["tool_agent"], dtype=object),
                "data_source": np.array(["default"], dtype=object),
                "extra_info": np.array([{}], dtype=object),
            },
            meta_info={"validate": False, "global_steps": 7},
        )

        result = asyncio.run(worker.generate_sequences(batch))

        calls = ray.get(server.get_calls.remote())
        assert len(calls) == 1
        call = calls[0]
        # compact server prompt ids + response ids
        assert call["prompt_ids"] == [201, 202, 303, 204, 11, 12, 13]
        assert call["sampling_params"]["prompt_logprobs_start_len"] == 5
        assert call["sampling_params"]["prompt_logprobs_expected_len"] == 3
        assert call["sampling_params"]["expected_mm_prefix_surplus"] == 2
        assert call["contract"]["logical_prompt_length"] == 6
        assert call["contract"]["server_prompt_length"] == 4
        assert call["contract"]["response_length"] == 3
        assert len(call["image_data"]) == 1
        assert result.batch["teacher_ids"].shape == result.batch["input_ids"].shape + torch.Size([2])
    finally:
        ray.shutdown()


def test_generate_sequences_multimodal_teacher_only_guidance_forwards_teacher_fewshot_images():
    ray.shutdown()
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    try:
        teacher_manager, server = _make_real_teacher_manager(max_model_len=128)
        runtime_image = Image.new("RGB", (4, 4), "red")
        fewshot_image = Image.new("RGB", (2, 2), "blue")
        worker = _RuntimeTeacherOnlyGenerateWorker(
            teacher_prompt_ids=[201, 202, 303, 303, 303, 204],
            teacher_server_manager=teacher_manager,
            processor=_FakeQwen2VLProcessor(),
            multi_modal_data={"images": [runtime_image]},
        )
        worker.teacher_fewshot_messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "fewshot user"}]},
            {"role": "assistant", "content": "fewshot answer"},
        ]
        worker.teacher_fewshot_images = [fewshot_image]
        batch = DataProto.from_dict(
            non_tensors={
                "raw_prompt": np.array(
                    [[{"role": "system", "content": [{"type": "text", "text": "Base system."}]}, {"role": "user", "content": "Question body."}]],
                    dtype=object,
                ),
                "agent_name": np.array(["tool_agent"], dtype=object),
                "data_source": np.array(["default"], dtype=object),
                "extra_info": np.array([{}], dtype=object),
            },
            meta_info={"validate": False, "global_steps": 7},
        )

        asyncio.run(worker.generate_sequences(batch))

        calls = ray.get(server.get_calls.remote())
        assert len(calls) == 1
        call = calls[0]
        assert len(call["image_data"]) == 2
        assert call["image_data"][0].size == fewshot_image.size
        assert call["image_data"][0].getpixel((0, 0)) == fewshot_image.getpixel((0, 0))
        assert call["image_data"][1].size == runtime_image.size
        assert call["image_data"][1].getpixel((0, 0)) == runtime_image.getpixel((0, 0))
    finally:
        ray.shutdown()


def test_load_teacher_system_prompt_rejects_empty_file(tmp_path):
    prompt_path = tmp_path / "teacher_prompt.txt"
    prompt_path.write_text(" \n\t", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_teacher_system_prompt(str(prompt_path))
