from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl.experimental.fully_async_policy.detach_utils import RolloutSample
from verl.experimental.fully_async_policy.hpt_assembler import HptBatchAssembler, _HptAgentLoopMaterializer
from verl.experimental.fully_async_policy.hpt_gate import HptRouteMetadata
from verl.experimental.fully_async_policy.hpt_payload import HptTauStore, HptTauToAgentLoopOutputAdapter
from verl.utils import hf_processor, hf_tokenizer

_MODEL_PATH = Path("models/Qwen3.5-0.8B")
_SMOKE_TRAIN_PARQUET = Path("data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet")
_COVERED_PROMPT_UIDS = (
    "tau_smoke_spreadsheet_bold_header_1_2",
    "tau_smoke_spreadsheet_calculate_product_prices_1_2",
)


@pytest.fixture(scope="module")
def qwen_smoke_assets():
    if not _MODEL_PATH.exists():
        pytest.skip(f"local Qwen3.5 smoke model not found: {_MODEL_PATH}")
    if not _SMOKE_TRAIN_PARQUET.exists():
        pytest.skip(f"Qwen3.7 tau smoke parquet not found: {_SMOKE_TRAIN_PARQUET}")

    tokenizer = hf_tokenizer(str(_MODEL_PATH), trust_remote_code=False)
    processor = hf_processor(str(_MODEL_PATH), trust_remote_code=False, use_fast=True)
    if processor is None:
        pytest.skip(f"local Qwen3.5 smoke model has no multimodal processor: {_MODEL_PATH}")

    store = HptTauStore.from_parquet(_SMOKE_TRAIN_PARQUET, messages_key="tau_messages")
    missing_uids = [prompt_uid for prompt_uid in _COVERED_PROMPT_UIDS if store.get(prompt_uid) is None]
    if missing_uids:
        pytest.skip(f"smoke parquet is missing covered tau* rows: {missing_uids}")

    return tokenizer, processor, store


def _real_smoke_config():
    return OmegaConf.create(
        {
            "async_hpt": {
                "enabled": True,
                "gamma": 1.0,
                "beta": 1.0,
                "alpha": 1.0,
                "loss_aggregation": "prompt_equal",
                "rl_old_logprob_source": "rollout",
                "tau_dataset_path": str(_SMOKE_TRAIN_PARQUET),
                "tau_messages_key": "tau_messages",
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
                "model": {
                    "path": str(_MODEL_PATH),
                },
                "actor": {
                    "policy_loss": {
                        "loss_mode": "vanilla",
                    },
                },
                "rollout": {
                    "name": "sglang",
                    "n": 8,
                    "temperature": 0.6,
                    "prompt_length": 3072,
                    "response_length": 51200,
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


def _sft_route(prompt_uid: str) -> HptRouteMetadata:
    return HptRouteMetadata(
        is_sft=True,
        prompt_uid=prompt_uid,
        group_uid=f"uid_{prompt_uid}",
        missing_tau=False,
        success_probability=0.0,
        success_count=0,
        total_count=8,
        gamma=1.0,
        success_threshold=0.0,
        success_score_key="success",
    )


def _assert_real_qwen_multimodal_batch(batch, processor) -> None:
    batch.check_consistency()
    assert tuple(batch.batch["prompts"].shape) == (1, 3072)
    assert tuple(batch.batch["responses"].shape) == (1, 51200)
    assert tuple(batch.batch["input_ids"].shape) == (1, 54272)
    assert tuple(batch.batch["attention_mask"].shape) == (1, 54272)
    assert batch.batch["position_ids"].shape[0] == 1
    assert batch.batch["position_ids"].shape[-1] == batch.batch["input_ids"].shape[-1]
    assert batch.batch["position_ids"].shape[1] == 4

    assert batch.batch["hpt_is_sft"].tolist() == [True]
    assert batch.batch["hpt_seq_weight"].tolist() == pytest.approx([1.0])
    assert batch.batch["hpt_loss_denominator"].tolist() == pytest.approx([1.0])
    assert batch.batch["hpt_length_divisor"].item() == pytest.approx(float(batch.batch["response_mask"].sum().item()))
    assert batch.batch["response_mask"].sum().item() > 0
    assert torch.count_nonzero(batch.batch["rollout_log_probs"]).item() == 0
    assert batch.batch["rm_scores"].sum().item() == pytest.approx(1.0)

    multi_modal_inputs = batch.non_tensor_batch["multi_modal_inputs"][0]
    assert {"image_grid_thw", "images_seqlens", "pixel_values"}.issubset(multi_modal_inputs)
    assert multi_modal_inputs["image_grid_thw"].ndim == 2
    assert multi_modal_inputs["pixel_values"].ndim == 2
    assert multi_modal_inputs["pixel_values"].shape[0] == int(multi_modal_inputs["images_seqlens"].sum().item())

    valid_input_ids = batch.batch["input_ids"][0][batch.batch["attention_mask"][0].bool()]
    image_token_count = int((valid_input_ids == processor.image_token_id).sum().item())
    merge_size = int(getattr(processor.image_processor, "merge_size", 1))
    expected_image_token_count = int(multi_modal_inputs["images_seqlens"].sum().item()) // (merge_size**2)
    assert image_token_count > 0
    assert image_token_count == expected_image_token_count


def test_qwen37_smoke_tau_rows_materialize_through_real_qwen_processor(qwen_smoke_assets):
    tokenizer, processor, store = qwen_smoke_assets
    config = _real_smoke_config()
    assembler = HptBatchAssembler(config=config, tokenizer=tokenizer, processor=processor)

    for prompt_uid in _COVERED_PROMPT_UIDS:
        payload = store[prompt_uid]
        route = _sft_route(prompt_uid)
        sample = RolloutSample(
            full_batch=payload,
            sample_id=prompt_uid,
            epoch=0,
            rollout_status={},
            hpt_route=route,
        )

        batch = assembler.materialize_rollout_sample(sample)
        batch = assembler.normalize_hpt_training_batch(batch, route)

        assert batch.non_tensor_batch["prompt_uid"].tolist() == [prompt_uid]
        assert batch.non_tensor_batch["uid"].tolist() == [f"sft_uid_{prompt_uid}"]
        _assert_real_qwen_multimodal_batch(batch, processor)


def test_tokenizer_only_tau_output_reproduces_real_processor_shape_mismatch(qwen_smoke_assets):
    tokenizer, processor, store = qwen_smoke_assets
    config = _real_smoke_config()
    prompt_uid = _COVERED_PROMPT_UIDS[0]
    payload = store[prompt_uid]

    output = HptTauToAgentLoopOutputAdapter(tokenizer=tokenizer, processor=None).to_agent_loop_output(payload)
    assert output.multi_modal_data.get("images")

    materializer = _HptAgentLoopMaterializer(config, tokenizer, processor)
    with pytest.raises(RuntimeError, match="shape mismatch|broadcast"):
        materializer.materialize_raw_outputs_sync(
            [output],
            {
                "raw_prompt": np.array([payload.messages], dtype=object),
                "uid": np.array(["bad_tokenizer_only_sft"], dtype=object),
            },
            validate=True,
        )
