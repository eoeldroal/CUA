from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.fully_async_policy.detach_utils import RolloutSample, assemble_batch_from_rollout_samples
from verl.experimental.fully_async_policy.hpt_assembler import HptBatchAssembler, _HptAgentLoopMaterializer
from verl.experimental.fully_async_policy.hpt_gate import HptRouteMetadata
from verl.experimental.fully_async_policy.hpt_payload import HptSftPayload
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.trainer.ppo.reward import extract_reward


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


def _config(*, beta: float = 0.7, alpha: float = 1.0, rollout_n: int = 4):
    return OmegaConf.create(
        {
            "async_hpt": {
                "enabled": True,
                "gamma": 0.0,
                "beta": beta,
                "alpha": alpha,
                "loss_aggregation": "prompt_equal",
                "rl_old_logprob_source": "rollout",
                "tau_dataset_path": "/tmp/tau.parquet",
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
                    "prompt_length": 32,
                    "response_length": 32,
                    "calculate_log_probs": True,
                    "multi_turn": {
                        "web_osgym_window_enable": False,
                        "web_osgym_window_history_n": 5,
                        "web_osgym_window_supervision_block_size": 1,
                    },
                },
            },
        }
    )


def _tau_messages(label: str = "A") -> list[dict]:
    return [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": label},
        {"role": "tool", "content": "O"},
        {"role": "assistant", "content": "B"},
    ]


def _route(
    *,
    is_sft: bool,
    prompt_uid: str,
    group_uid: str,
    total_count: int = 4,
) -> HptRouteMetadata:
    return HptRouteMetadata(
        is_sft=is_sft,
        prompt_uid=prompt_uid,
        group_uid=group_uid,
        missing_tau=False,
        success_probability=0.0 if is_sft else 1.0,
        success_count=0 if is_sft else total_count,
        total_count=total_count,
        gamma=0.0,
        success_threshold=0.0,
        success_score_key="success",
    )


def _sft_sample(*, prompt_uid: str = "p-sft", group_uid: str = "uid_sft", messages=None) -> RolloutSample:
    messages = _tau_messages() if messages is None else messages
    return RolloutSample(
        full_batch=HptSftPayload(prompt_uid=prompt_uid, messages=messages),
        sample_id="sample_sft",
        epoch=0,
        rollout_status={"worker": "sft"},
        hpt_route=_route(is_sft=True, prompt_uid=prompt_uid, group_uid=group_uid),
    )


def _rl_dataproto(
    *,
    prompt_uid: str = "p-rl",
    group_uid: str = "uid_rl",
    rows: int = 4,
    response_width: int = 32,
    include_rollout_log_probs: bool = True,
) -> DataProto:
    prompt_width = 32
    prompts = torch.arange(prompt_width, dtype=torch.long).unsqueeze(0).repeat(rows, 1)
    responses = torch.arange(response_width, dtype=torch.long).unsqueeze(0).repeat(rows, 1) + 100
    input_ids = torch.cat([prompts, responses], dim=-1)
    attention_mask = torch.ones(rows, prompt_width + response_width, dtype=torch.long)
    position_ids = torch.arange(prompt_width + response_width, dtype=torch.long).unsqueeze(0).repeat(rows, 1)
    response_mask = torch.ones(rows, response_width, dtype=torch.long)
    tensors = {
        "prompts": prompts,
        "responses": responses,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "response_mask": response_mask,
        "rm_scores": torch.zeros(rows, response_width, dtype=torch.float32),
    }
    tensors["rm_scores"][:, -1] = torch.linspace(0.1, 0.4, rows)
    if include_rollout_log_probs:
        tensors["rollout_log_probs"] = torch.full((rows, response_width), -0.5, dtype=torch.float32)

    return DataProto.from_dict(
        tensors=tensors,
        non_tensors={
            "uid": np.array([group_uid] * rows, dtype=object),
            "prompt_uid": np.array([prompt_uid] * rows, dtype=object),
            "index": np.array([11] * rows, dtype=object),
            "extra_info": np.array([{"prompt_uid": prompt_uid, "success": 1.0}] * rows, dtype=object),
            "min_global_steps": np.array([3] * rows, dtype=object),
            "max_global_steps": np.array([3] * rows, dtype=object),
        },
        meta_info={
            "metrics": [{"generate_sequences": 0.11, "tool_calls": 0.03} for _ in range(rows)],
        },
    )


def _rl_sample(
    *,
    prompt_uid: str = "p-rl",
    group_uid: str = "uid_rl",
    include_rollout_log_probs: bool = True,
) -> RolloutSample:
    return RolloutSample(
        full_batch=_rl_dataproto(
            prompt_uid=prompt_uid,
            group_uid=group_uid,
            include_rollout_log_probs=include_rollout_log_probs,
        ),
        sample_id="sample_rl",
        epoch=0,
        rollout_status={"worker": "rl"},
        hpt_route=_route(is_sft=False, prompt_uid=prompt_uid, group_uid=group_uid),
    )


def _assemble(samples, *, config=None, balance_batch=None):
    return assemble_batch_from_rollout_samples(
        samples,
        tokenizer=_TinyChatTokenizer(),
        config=_config() if config is None else config,
        balance_batch=balance_batch,
        processor=None,
    )


def test_hpt_assembly_materializes_sft_payload_and_adds_loss_visible_fields():
    batch = _assemble([_sft_sample()])

    batch.check_consistency()
    assert len(batch) == 1
    assert batch.non_tensor_batch["uid"].tolist() == ["sft_uid_sft"]
    assert batch.non_tensor_batch["prompt_uid"].tolist() == ["p-sft"]
    assert batch.non_tensor_batch["min_global_steps"].tolist() == [0]
    assert batch.non_tensor_batch["max_global_steps"].tolist() == [0]

    assert batch.batch["hpt_is_sft"].tolist() == [True]
    assert batch.batch["hpt_seq_weight"].tolist() == [1.0]
    assert batch.batch["hpt_loss_denominator"].tolist() == [1.0]
    assert batch.batch["hpt_length_divisor"].tolist() == [4.0]
    assert torch.count_nonzero(batch.batch["rollout_log_probs"]).item() == 0
    assert math.isclose(float(batch.batch["rm_scores"].sum().item()), 0.7, rel_tol=1e-6)
    supervised_positions = batch.batch["response_mask"][0].nonzero(as_tuple=True)[0]
    assert supervised_positions.numel() == 4
    assert batch.batch["rm_scores"][0, supervised_positions[-1]].item() == pytest.approx(0.7)


def test_hpt_batch_assembler_passes_processor_to_tau_adapter():
    processor = object()

    assembler = HptBatchAssembler(config=_config(), tokenizer=_TinyChatTokenizer(), processor=processor)

    assert assembler.adapter.processor is processor


def test_hpt_batch_assembler_passes_active_tool_schema_to_tau_adapter(tmp_path):
    tool_schema = {
        "type": "function",
        "function": {
            "name": "computer_use",
            "parameters": {
                "type": "object",
                "properties": {"action": {"type": "string", "enum": ["left_click"]}},
                "required": ["action"],
            },
        },
    }
    tool_config_path = tmp_path / "webgym_rl_tool_config.yaml"
    tool_config_path.write_text(
        """
tools:
  - class_name: verl.tools.web_osgym_tool.WebOsGymTool
    config: {}
    tool_schema:
      type: function
      function:
        name: computer_use
        parameters:
          type: object
          properties:
            action:
              type: string
              enum:
                - left_click
          required:
            - action
""",
        encoding="utf-8",
    )
    config = _config()
    OmegaConf.update(
        config,
        "actor_rollout_ref.rollout.multi_turn.tool_config_path",
        str(tool_config_path),
        merge=True,
    )

    assembler = HptBatchAssembler(config=config, tokenizer=_TinyChatTokenizer())

    assert assembler.adapter.tools == [tool_schema]


def test_hpt_materializer_reuses_cached_multimodal_inputs_without_processor_recompute():
    materializer = object.__new__(_HptAgentLoopMaterializer)
    cached = {
        "image_grid_thw": torch.tensor([[1, 2, 3]], dtype=torch.long),
        "pixel_values": torch.ones(6, 4),
    }
    output = type("Output", (), {"extra_fields": {"hpt_multi_modal_inputs": cached}})()

    result = materializer._compute_multi_modal_inputs(output, input_ids=torch.ones(1, 8, dtype=torch.long))

    assert result["pixel_values"] is cached["pixel_values"]
    assert result["image_grid_thw"] is cached["image_grid_thw"]
    assert result["images_seqlens"].tolist() == [6]
    assert "hpt_multi_modal_inputs" not in output.extra_fields


def test_hpt_assembly_mixes_rl_and_sft_with_common_schema_and_prompt_equal_denominator():
    batch = _assemble([_rl_sample(), _sft_sample()])

    batch.check_consistency()
    assert len(batch) == 5
    assert batch.non_tensor_batch["uid"].tolist() == ["uid_rl", "uid_rl", "uid_rl", "uid_rl", "sft_uid_sft"]
    assert batch.non_tensor_batch["prompt_uid"].tolist() == ["p-rl", "p-rl", "p-rl", "p-rl", "p-sft"]
    assert batch.batch["hpt_is_sft"].tolist() == [False, False, False, False, True]
    assert batch.batch["hpt_seq_weight"].tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25, 1.0])
    assert batch.batch["hpt_loss_denominator"].tolist() == pytest.approx([2.0] * 5)
    assert set(["rollout_log_probs", "rm_scores", "hpt_is_sft", "hpt_seq_weight"]).issubset(batch.batch.keys())
    assert batch.non_tensor_batch["processing_times"][:4].tolist() == pytest.approx([0.11] * 4)
    assert batch.non_tensor_batch["tool_calls_times"][:4].tolist() == pytest.approx([0.03] * 4)


def test_hpt_assembly_fails_closed_when_sft_route_payload_is_not_hpt_payload():
    sample = _sft_sample()
    sample.full_batch = _rl_dataproto()

    with pytest.raises(TypeError, match="HptSftPayload"):
        _assemble([sample])


def test_hpt_assembly_fails_closed_when_sft_payload_prompt_uid_does_not_match_route():
    sample = _sft_sample(prompt_uid="p-sft")
    sample.full_batch = HptSftPayload(prompt_uid="other-prompt", messages=_tau_messages())

    with pytest.raises(ValueError, match="prompt_uid"):
        _assemble([sample])


def test_hpt_assembly_fails_closed_when_rl_route_missing_rollout_log_probs():
    sample = _rl_sample(include_rollout_log_probs=False)

    with pytest.raises(ValueError, match="rollout_log_probs"):
        _assemble([sample])


def test_hpt_assembly_padding_neutralizes_hpt_fields_and_masks():
    class _BalanceBatch:
        actor_rollout_wg = object()

        def _get_dp_size(self, actor_rollout_wg, role):
            assert actor_rollout_wg is self.actor_rollout_wg
            assert role == "actor"
            return 2

        def __call__(self, batch, metrics):
            del batch, metrics

    balance_batch = _BalanceBatch()
    batch = _assemble([_sft_sample()], balance_batch=balance_batch.__call__)

    batch.check_consistency()
    assert len(batch) == 2
    assert batch.non_tensor_batch["uid"][1].startswith("fully_async_pad_")
    assert batch.batch["hpt_seq_weight"].tolist() == [1.0, 0.0]
    assert batch.batch["hpt_is_sft"].tolist() == [True, False]
    assert batch.batch["hpt_length_divisor"].tolist() == [4.0, 1.0]
    assert batch.batch["response_mask"][1].sum().item() == 0
    assert batch.batch["rm_scores"][1].sum().item() == 0
    assert batch.batch["rollout_log_probs"][1].sum().item() == 0
    assert batch.batch["hpt_loss_denominator"].tolist() == [1.0, 1.0]


def test_hpt_assembly_feeds_existing_grpo_advantage_with_sft_beta_singleton():
    batch = _assemble([_rl_sample(), _sft_sample()])
    reward_tensor, reward_extra_infos_dict = extract_reward(batch)
    assert reward_extra_infos_dict == {}

    batch.batch["token_level_rewards"] = reward_tensor
    batch = compute_advantage(
        batch,
        adv_estimator=AdvantageEstimator.GRPO,
        norm_adv_by_std_in_grpo=False,
    )

    sft_row = batch.batch["hpt_is_sft"].nonzero(as_tuple=True)[0].item()
    sft_mask = batch.batch["response_mask"][sft_row].to(torch.bool)
    sft_advantage = batch.batch["advantages"][sft_row]

    torch.testing.assert_close(sft_advantage[sft_mask], torch.full_like(sft_advantage[sft_mask], 0.7))
    assert torch.count_nonzero(sft_advantage[~sft_mask]).item() == 0
    assert batch.non_tensor_batch["uid"][sft_row] == "sft_uid_sft"
