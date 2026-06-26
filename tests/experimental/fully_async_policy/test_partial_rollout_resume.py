import pytest
import numpy as np
from omegaconf import OmegaConf
import torch

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AsyncLLMServerManager
from verl.experimental.fully_async_policy.detach_utils import _DeferredAgentLoopMaterializer
from verl.experimental.fully_async_policy.agent_loop.agent_loop import FullyAsyncLLMServerManager
from verl.workers.rollout.replica import TokenOutput


class _TinyPadTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def pad(self, encoded, *, padding, max_length, return_tensors, return_attention_mask=True):
        assert padding == "max_length"
        assert return_tensors == "pt"
        input_ids = list(encoded["input_ids"])
        pad_width = max_length - len(input_ids)
        if pad_width < 0:
            raise ValueError("sequence is longer than max_length")
        if self.padding_side == "left":
            padded = [self.pad_token_id] * pad_width + input_ids
            attention = [0] * pad_width + [1] * len(input_ids)
        else:
            padded = input_ids + [self.pad_token_id] * pad_width
            attention = [1] * len(input_ids) + [0] * pad_width
        result = {"input_ids": torch.tensor([padded], dtype=torch.long)}
        if return_attention_mask:
            result["attention_mask"] = torch.tensor([attention], dtype=torch.long)
        return result


def _manager(*, partial_rollout: bool = True, calculate_log_probs: bool = True):
    manager = object.__new__(FullyAsyncLLMServerManager)
    manager.config = OmegaConf.create(
        {
            "async_training": {"partial_rollout": partial_rollout},
            "actor_rollout_ref": {"rollout": {"calculate_log_probs": calculate_log_probs}},
        }
    )
    return manager


def _materializer_config():
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": "dummy"},
                "rollout": {
                    "name": "sglang",
                    "prompt_length": 5,
                    "response_length": 6,
                    "calculate_log_probs": True,
                    "multi_turn": {
                        "enable": True,
                        "web_osgym_window_enable": False,
                    },
                },
            }
        }
    )


@pytest.mark.asyncio
async def test_partial_rollout_resume_concatenates_token_logprobs_and_step_span(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[10, 11],
            log_probs=[-0.1, -0.2],
            stop_reason="abort",
            num_preempted=1,
            extra_fields={"global_steps": 25},
        ),
        TokenOutput(
            token_ids=[12],
            log_probs=[-0.3],
            stop_reason="stop",
            num_preempted=2,
            extra_fields={"global_steps": 26},
        ),
    ]
    seen_prompts = []

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, image_data, video_data
        seen_prompts.append((list(prompt_ids), dict(sampling_params)))
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    result = await _manager().generate(
        "request-1",
        prompt_ids=[1, 2, 3],
        sampling_params={"max_new_tokens": 8},
    )

    assert seen_prompts == [
        ([1, 2, 3], {"max_new_tokens": 8}),
        ([1, 2, 3, 10, 11], {"max_new_tokens": 6}),
    ]
    assert result.token_ids == [10, 11, 12]
    assert result.log_probs == [-0.1, -0.2, -0.3]
    assert result.stop_reason == "stop"
    assert result.num_preempted == 3
    assert result.extra_fields["global_steps"] == 26
    assert result.extra_fields["min_global_steps"] == 25
    assert result.extra_fields["max_global_steps"] == 26
    assert result.extra_fields["partial_rollout_resume_count"] == 1


@pytest.mark.asyncio
async def test_partial_rollout_resume_preserves_rollout_diagnostics(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[10, 11],
            log_probs=[-0.1, -0.2],
            stop_reason="abort",
            extra_fields={
                "global_steps": 25,
                "rollout_server_id": "server-0",
                "rollout_request_id": "request-1",
                "rollout_request_instance_id": "chunk-0",
                "rollout_prompt_token_count": 3,
                "rollout_image_count": 2,
                "rollout_video_count": 0,
                "rollout_remote_generate_ms": 1200.5,
            },
        ),
        TokenOutput(
            token_ids=[12],
            log_probs=[-0.3],
            stop_reason="stop",
            extra_fields={
                "global_steps": 26,
                "rollout_server_id": "server-0",
                "rollout_request_id": "request-1",
                "rollout_request_instance_id": "chunk-1",
                "rollout_prompt_token_count": 5,
                "rollout_image_count": 2,
                "rollout_video_count": 0,
                "rollout_remote_generate_ms": 345.5,
            },
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    result = await _manager().generate(
        "request-1",
        prompt_ids=[1, 2, 3],
        sampling_params={"max_new_tokens": 8},
    )

    assert result.extra_fields["rollout_server_id"] == "server-0"
    assert result.extra_fields["rollout_request_id"] == "request-1"
    assert result.extra_fields["rollout_request_instance_id"] == "chunk-1"
    assert result.extra_fields["rollout_prompt_token_count"] == 5
    assert result.extra_fields["rollout_image_count"] == 2
    assert result.extra_fields["rollout_video_count"] == 0
    assert result.extra_fields["rollout_remote_generate_ms"] == 1546.0
    assert result.extra_fields["rollout_remote_generate_chunk_count"] == 2


@pytest.mark.asyncio
async def test_partial_rollout_resume_handles_multiple_abort_chunks(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[10],
            log_probs=[-0.1],
            stop_reason="abort",
            num_preempted=1,
            extra_fields={"global_steps": 25},
        ),
        TokenOutput(
            token_ids=[11],
            log_probs=[-0.2],
            stop_reason="aborted",
            num_preempted=2,
            extra_fields={"global_steps": 26},
        ),
        TokenOutput(
            token_ids=[12],
            log_probs=[-0.3],
            stop_reason="stop",
            num_preempted=3,
            extra_fields={"global_steps": 27},
        ),
    ]
    seen_prompts = []

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, image_data, video_data
        seen_prompts.append((list(prompt_ids), dict(sampling_params)))
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    result = await _manager().generate(
        "request-1",
        prompt_ids=[1, 2],
        sampling_params={"max_new_tokens": 5},
    )

    assert seen_prompts == [
        ([1, 2], {"max_new_tokens": 5}),
        ([1, 2, 10], {"max_new_tokens": 4}),
        ([1, 2, 10, 11], {"max_new_tokens": 3}),
    ]
    assert result.token_ids == [10, 11, 12]
    assert result.log_probs == [-0.1, -0.2, -0.3]
    assert result.num_preempted == 6
    assert result.extra_fields["min_global_steps"] == 25
    assert result.extra_fields["max_global_steps"] == 27
    assert result.extra_fields["partial_rollout_resume_count"] == 2


@pytest.mark.asyncio
async def test_partial_rollout_false_keeps_abort_without_resume(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[10],
            log_probs=[-0.1],
            stop_reason="abort",
            extra_fields={"global_steps": 25},
        ),
        TokenOutput(
            token_ids=[11],
            log_probs=[-0.2],
            stop_reason="stop",
            extra_fields={"global_steps": 26},
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    result = await _manager(partial_rollout=False).generate(
        "request-1",
        prompt_ids=[1],
        sampling_params={"max_new_tokens": 4},
    )

    assert result.token_ids == [10]
    assert result.log_probs == [-0.1]
    assert result.stop_reason == "abort"
    assert result.extra_fields["partial_rollout_resume_count"] == 0
    assert len(outputs) == 1


@pytest.mark.asyncio
async def test_partial_rollout_allows_missing_logprobs_when_rollout_logprobs_not_requested(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[10],
            log_probs=None,
            stop_reason="abort",
            extra_fields={"global_steps": 25},
        ),
        TokenOutput(
            token_ids=[11],
            log_probs=None,
            stop_reason="stop",
            extra_fields={"global_steps": 26},
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    result = await _manager(calculate_log_probs=False).generate(
        "request-1",
        prompt_ids=[1],
        sampling_params={"max_new_tokens": 4},
    )

    assert result.token_ids == [10, 11]
    assert result.log_probs == []
    assert result.extra_fields["partial_rollout_resume_count"] == 1


@pytest.mark.asyncio
async def test_partial_rollout_allows_one_empty_abort_before_recovery(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[],
            log_probs=[],
            stop_reason="abort",
            extra_fields={"global_steps": 25},
        ),
        TokenOutput(
            token_ids=[10],
            log_probs=[-0.1],
            stop_reason="stop",
            extra_fields={"global_steps": 26},
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    result = await _manager().generate(
        "request-1",
        prompt_ids=[1],
        sampling_params={"max_new_tokens": 4},
    )

    assert result.token_ids == [10]
    assert result.log_probs == [-0.1]
    assert result.stop_reason == "stop"
    assert result.extra_fields["partial_rollout_resume_count"] == 1


@pytest.mark.asyncio
async def test_partial_rollout_stops_after_repeated_empty_abort_without_progress(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[],
            log_probs=[],
            stop_reason="abort",
            extra_fields={"global_steps": 25},
        ),
        TokenOutput(
            token_ids=[],
            log_probs=[],
            stop_reason="aborted",
            extra_fields={"global_steps": 26},
        ),
        TokenOutput(
            token_ids=[10],
            log_probs=[-0.1],
            stop_reason="stop",
            extra_fields={"global_steps": 27},
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    result = await _manager().generate(
        "request-1",
        prompt_ids=[1],
        sampling_params={"max_new_tokens": 4},
    )

    assert result.token_ids == []
    assert result.log_probs == []
    assert result.stop_reason == "aborted"
    assert result.extra_fields["partial_rollout_resume_count"] == 1
    assert len(outputs) == 1


def test_recovered_partial_rollout_materializes_rollout_logprobs_and_metadata():
    materializer = _DeferredAgentLoopMaterializer(
        config=_materializer_config(),
        tokenizer=_TinyPadTokenizer(),
        processor=None,
    )
    output = AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[10, 11, 12],
        response_mask=[1, 1, 1],
        response_logprobs=[-0.1, -0.2, -0.3],
        reward_score=0.7,
        num_turns=1,
        metrics=AgentLoopMetrics(generate_sequences=1.25, tool_calls=0.5),
        extra_fields={
            "global_steps": 26,
            "min_global_steps": 25,
            "max_global_steps": 26,
            "partial_rollout_resume_count": 1,
            "reward_extra_info": {"success": 1.0},
        },
    )

    batch = materializer.materialize_raw_outputs_sync(
        [output],
        {
            "raw_prompt": np.array([[{"role": "user", "content": "task"}]], dtype=object),
            "uid": np.array(["sample-1"], dtype=object),
            "prompt_uid": np.array(["prompt-1"], dtype=object),
            "index": np.array([0], dtype=object),
        },
        validate=False,
    )

    batch.check_consistency()
    assert batch.batch["responses"].tolist() == [[10, 11, 12, 0, 0, 0]]
    assert batch.batch["response_mask"].tolist() == [[1, 1, 1, 0, 0, 0]]
    torch.testing.assert_close(
        batch.batch["rollout_log_probs"],
        torch.tensor([[-0.1, -0.2, -0.3, 0.0, 0.0, 0.0]], dtype=torch.float32),
    )
    torch.testing.assert_close(
        batch.batch["rm_scores"],
        torch.tensor([[0.0, 0.0, 0.7, 0.0, 0.0, 0.0]], dtype=torch.float32),
    )
    assert batch.non_tensor_batch["min_global_steps"].tolist() == [25]
    assert batch.non_tensor_batch["max_global_steps"].tolist() == [26]
    assert batch.non_tensor_batch["partial_rollout_resume_count"].tolist() == [1]


@pytest.mark.asyncio
async def test_partial_rollout_fails_closed_when_generated_chunk_lacks_logprobs(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[10],
            log_probs=[-0.1],
            stop_reason="abort",
            extra_fields={"global_steps": 25},
        ),
        TokenOutput(
            token_ids=[11],
            log_probs=None,
            stop_reason="stop",
            extra_fields={"global_steps": 26},
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    with pytest.raises(ValueError, match="log_probs are missing"):
        await _manager().generate("request-1", prompt_ids=[1], sampling_params={"max_new_tokens": 4})


@pytest.mark.asyncio
async def test_partial_rollout_fails_closed_when_chunk_logprob_length_mismatches_tokens(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[10, 11],
            log_probs=[-0.1],
            stop_reason="stop",
            extra_fields={"global_steps": 25},
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    with pytest.raises(ValueError, match="log_probs length"):
        await _manager().generate("request-1", prompt_ids=[1], sampling_params={"max_new_tokens": 4})


@pytest.mark.asyncio
async def test_partial_rollout_fails_closed_when_empty_chunk_has_stray_logprob(monkeypatch):
    outputs = [
        TokenOutput(
            token_ids=[],
            log_probs=[-0.1],
            stop_reason="stop",
            extra_fields={"global_steps": 25},
        ),
    ]

    async def fake_generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del self, request_id, prompt_ids, sampling_params, image_data, video_data
        return outputs.pop(0)

    monkeypatch.setattr(AsyncLLMServerManager, "generate", fake_generate)

    with pytest.raises(ValueError, match="log_probs length"):
        await _manager().generate("request-1", prompt_ids=[1], sampling_params={"max_new_tokens": 4})
