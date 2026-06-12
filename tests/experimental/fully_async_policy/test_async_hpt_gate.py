from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, DeferredAgentLoopOutputs
from verl.experimental.fully_async_policy.detach_utils import RolloutSample
from verl.experimental.fully_async_policy.hpt_config import AsyncHptConfig
from verl.experimental.fully_async_policy.hpt_gate import (
    HptRolloutGate,
    assign_training_group_uid,
    build_hpt_rollout_gate,
    extract_group_scores,
    extract_prompt_uid_from_generation_batch,
)
from verl.experimental.fully_async_policy.hpt_payload import HptSftPayload, HptTauStore
from verl.protocol import DataProto


def _messages(label: str = "A") -> list[dict]:
    return [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": label},
    ]


def _hpt_config(**overrides) -> AsyncHptConfig:
    payload = {
        "enabled": True,
        "gamma": 0.0,
        "tau_dataset_path": "/tmp/tau.parquet",
        "success_score_key": "success",
        "success_threshold": 0.0,
        "fail_on_missing_tau": False,
    }
    payload.update(overrides)
    return AsyncHptConfig.model_validate(payload)


def _tau_store(*prompt_uids: str) -> HptTauStore:
    return HptTauStore(
        {
            prompt_uid: HptSftPayload(prompt_uid=prompt_uid, messages=_messages(prompt_uid))
            for prompt_uid in prompt_uids
        }
    )


def _source_batch(prompt_uids: list[str]) -> DataProto:
    batch_size = len(prompt_uids)
    return DataProto.from_dict(
        tensors={"prompts": torch.ones(batch_size, 3, dtype=torch.long)},
        non_tensors={"prompt_uid": np.array(prompt_uids, dtype=object)},
    )


def _generated_dataproto(scores: list[float], *, score_key: str = "success") -> DataProto:
    batch_size = len(scores)
    return DataProto.from_dict(
        tensors={
            "responses": torch.ones(batch_size, 2, dtype=torch.long),
            "response_mask": torch.ones(batch_size, 2, dtype=torch.long),
        },
        non_tensors={
            "extra_info": np.array([{score_key: score, "row": idx} for idx, score in enumerate(scores)], dtype=object)
        },
    )


def _generated_dataproto_with_prompt_uid(scores: list[float], prompt_uids: list[str]) -> DataProto:
    batch = _generated_dataproto(scores)
    batch.non_tensor_batch["prompt_uid"] = np.array(prompt_uids, dtype=object)
    return batch


def _generated_deferred(scores: list[float], *, score_key: str = "success") -> DeferredAgentLoopOutputs:
    raw_outputs = [
        AgentLoopOutput(
            prompt_ids=[1],
            response_ids=[2],
            response_mask=[1],
            response_logprobs=[-0.1],
            reward_score=None,
            metrics=AgentLoopMetrics(),
            extra_fields={"reward_extra_info": {score_key: score}},
        )
        for score in scores
    ]
    return DeferredAgentLoopOutputs(
        raw_outputs=raw_outputs,
        input_non_tensor_batch={},
        validate=False,
    )


def _rollout_sample(source_batch: DataProto, sample_id: str = "sample_0") -> RolloutSample:
    return RolloutSample(
        full_batch=source_batch,
        sample_id=sample_id,
        epoch=0,
        rollout_status={},
    )


def _fully_async_config(tau_dataset_path: str | None, *, enabled: bool = True, tau_messages_key: str = "tau_messages"):
    return OmegaConf.create(
        {
            "async_hpt": {
                "enabled": enabled,
                "gamma": 0.0,
                "tau_dataset_path": tau_dataset_path,
                "tau_messages_key": tau_messages_key,
                "success_score_key": "success",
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
                "actor": {
                    "policy_loss": {
                        "loss_mode": "vanilla",
                    },
                },
                "rollout": {
                    "n": 4,
                    "calculate_log_probs": True,
                },
            },
        }
    )


def test_build_hpt_rollout_gate_loads_tau_store_from_fully_async_config(tmp_path):
    tau_path = tmp_path / "tau.parquet"
    import pandas as pd

    pd.DataFrame([{"prompt_uid": "p0", "tau_messages": _messages("p0")}]).to_parquet(tau_path)

    gate = build_hpt_rollout_gate(_fully_async_config(str(tau_path)))

    assert isinstance(gate, HptRolloutGate)
    assert gate.rollout_n == 4
    assert gate.tau_store["p0"].messages == _messages("p0")


def test_build_hpt_rollout_gate_can_load_legacy_messages_column_when_explicit(tmp_path):
    tau_path = tmp_path / "legacy_tau.parquet"
    import pandas as pd

    pd.DataFrame([{"prompt_uid": "p0", "messages": _messages("p0")}]).to_parquet(tau_path)

    gate = build_hpt_rollout_gate(_fully_async_config(str(tau_path), tau_messages_key="messages"))

    assert isinstance(gate, HptRolloutGate)
    assert gate.tau_store["p0"].messages == _messages("p0")


def test_build_hpt_rollout_gate_is_noop_when_hpt_disabled():
    gate = build_hpt_rollout_gate(_fully_async_config(None, enabled=False))

    assert gate is None


def test_gate_routes_successful_dataproto_group_to_rl_and_preserves_prompt_uid_separately():
    gate = HptRolloutGate(config=_hpt_config(gamma=0.25), tau_store=_tau_store("p0"), rollout_n=4)
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    generated_batch = _generated_dataproto([0.0, 1.0, 0.0, 1.0])
    rollout_sample = _rollout_sample(source_batch, sample_id="sample_7")

    route = gate.route_rollout_sample(
        rollout_sample,
        source_batch=source_batch,
        generated_batch=generated_batch,
    )

    assert route.is_sft is False
    assert route.missing_tau is False
    assert route.prompt_uid == "p0"
    assert route.group_uid == "uid_sample_7"
    assert route.success_count == 2
    assert route.total_count == 4
    assert route.success_probability == 0.5
    assert rollout_sample.full_batch is generated_batch
    assert rollout_sample.hpt_route == route
    assert rollout_sample.full_batch.non_tensor_batch["uid"].tolist() == ["uid_sample_7"] * 4
    assert rollout_sample.full_batch.non_tensor_batch["prompt_uid"].tolist() == ["p0"] * 4


@pytest.mark.parametrize(
    (
        "scores",
        "success_threshold",
        "gamma",
        "expected_success_count",
        "expected_success_probability",
        "expected_is_sft",
    ),
    [
        pytest.param([0.0, 0.0, 0.0, 0.0], 0.0, 0.0, 0, 0.0, True, id="all_zero_routes_to_tau"),
        pytest.param([0.0, 0.25, 0.0, 0.0], 0.0, 0.25, 1, 0.25, True, id="single_fractional_success_at_gamma_routes_to_tau"),
        pytest.param([0.0, 0.25, 1.0, 0.0], 0.0, 0.25, 2, 0.5, False, id="fractional_and_full_success_above_gamma_routes_to_rl"),
        pytest.param([1.0, 1.0, 1.0, 1.0], 0.0, 0.75, 4, 1.0, False, id="all_one_routes_to_rl"),
        pytest.param([0.0, 0.5, 0.75, 1.0], 0.5, 0.5, 2, 0.5, True, id="score_equal_to_threshold_is_not_success"),
        pytest.param([0.0, 0.5, 0.75, 1.0], 0.49, 0.5, 3, 0.75, False, id="score_above_threshold_counts_as_success"),
    ],
)
def test_gate_routes_realistic_webgym_score_ranges(
    scores,
    success_threshold,
    gamma,
    expected_success_count,
    expected_success_probability,
    expected_is_sft,
):
    gate = HptRolloutGate(
        config=_hpt_config(gamma=gamma, success_threshold=success_threshold),
        tau_store=_tau_store("p0"),
        rollout_n=4,
    )
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    generated_batch = _generated_dataproto(scores)
    rollout_sample = _rollout_sample(source_batch)

    route = gate.route_rollout_sample(
        rollout_sample,
        source_batch=source_batch,
        generated_batch=generated_batch,
    )

    assert route.success_count == expected_success_count
    assert route.success_probability == expected_success_probability
    assert route.is_sft is expected_is_sft
    if expected_is_sft:
        assert isinstance(rollout_sample.full_batch, HptSftPayload)
        assert rollout_sample.full_batch.prompt_uid == "p0"
    else:
        assert rollout_sample.full_batch is generated_batch
        assert rollout_sample.full_batch.non_tensor_batch["uid"].tolist() == ["uid_sample_0"] * 4


def test_gate_routes_failed_group_to_sft_payload_when_tau_exists():
    gate = HptRolloutGate(config=_hpt_config(gamma=0.0), tau_store=_tau_store("p0"), rollout_n=4)
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    generated_batch = _generated_dataproto([0.0, 0.0, 0.0, 0.0])
    rollout_sample = _rollout_sample(source_batch)

    route = gate.route_rollout_sample(
        rollout_sample,
        source_batch=source_batch,
        generated_batch=generated_batch,
        group_uid="custom_group",
    )

    assert route.is_sft is True
    assert route.group_uid == "custom_group"
    assert route.success_probability == 0.0
    assert isinstance(rollout_sample.full_batch, HptSftPayload)
    assert rollout_sample.full_batch.prompt_uid == "p0"
    assert rollout_sample.full_batch.messages == _messages("p0")


def test_gate_falls_back_to_rl_with_visible_metadata_when_tau_is_missing():
    gate = HptRolloutGate(config=_hpt_config(gamma=0.0), tau_store=_tau_store(), rollout_n=4)
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    generated_batch = _generated_dataproto([0.0, 0.0, 0.0, 0.0])
    rollout_sample = _rollout_sample(source_batch)

    route = gate.route_rollout_sample(
        rollout_sample,
        source_batch=source_batch,
        generated_batch=generated_batch,
    )

    assert route.is_sft is False
    assert route.missing_tau is True
    assert gate.missing_tau_count == 1
    assert rollout_sample.full_batch is generated_batch
    assert rollout_sample.full_batch.non_tensor_batch["uid"].tolist() == ["uid_sample_0"] * 4


def test_gate_raises_when_tau_is_missing_and_fail_on_missing_tau_enabled():
    gate = HptRolloutGate(
        config=_hpt_config(gamma=0.0, fail_on_missing_tau=True),
        tau_store=_tau_store(),
        rollout_n=4,
    )
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    generated_batch = _generated_dataproto([0.0, 0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="Missing tau\\*.*p0"):
        gate.route_rollout_sample(
            _rollout_sample(source_batch),
            source_batch=source_batch,
            generated_batch=generated_batch,
        )


def test_gate_extracts_scores_and_assigns_uid_for_deferred_rollout_outputs():
    gate = HptRolloutGate(config=_hpt_config(gamma=0.25), tau_store=_tau_store("p0"), rollout_n=4)
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    deferred = _generated_deferred([1.0, 1.0, 0.0, 0.0])
    rollout_sample = _rollout_sample(source_batch)

    route = gate.route_rollout_sample(
        rollout_sample,
        source_batch=source_batch,
        generated_batch=deferred,
        group_uid="deferred_group",
    )

    assert route.is_sft is False
    assert route.success_probability == 0.5
    assert rollout_sample.full_batch is deferred
    assert deferred.input_non_tensor_batch["uid"].tolist() == ["deferred_group"] * 4


@pytest.mark.parametrize(
    ("prompt_uids", "match"),
    [
        ([], "prompt_uid"),
        (["p0", "p1"], "same prompt_uid"),
    ],
)
def test_gate_fails_closed_when_source_prompt_uid_is_missing_or_mixed(prompt_uids, match):
    gate = HptRolloutGate(config=_hpt_config(gamma=0.0), tau_store=_tau_store("p0"), rollout_n=4)
    source_batch = _source_batch(prompt_uids)
    generated_batch = _generated_dataproto([0.0, 0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match=match):
        gate.route_rollout_sample(
            _rollout_sample(source_batch),
            source_batch=source_batch,
            generated_batch=generated_batch,
        )


def test_gate_fails_closed_when_score_count_does_not_match_rollout_n():
    gate = HptRolloutGate(config=_hpt_config(gamma=0.0), tau_store=_tau_store("p0"), rollout_n=4)
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    generated_batch = _generated_dataproto([0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="expected 4 scores"):
        gate.route_rollout_sample(
            _rollout_sample(source_batch),
            source_batch=source_batch,
            generated_batch=generated_batch,
        )


def test_gate_fails_closed_when_generated_payload_has_conflicting_prompt_uid():
    gate = HptRolloutGate(config=_hpt_config(gamma=0.0), tau_store=_tau_store("p0"), rollout_n=4)
    source_batch = _source_batch(["p0", "p0", "p0", "p0"])
    generated_batch = _generated_dataproto_with_prompt_uid(
        [0.0, 0.0, 0.0, 0.0],
        ["p0", "p0", "p1", "p0"],
    )

    with pytest.raises(ValueError, match="prompt_uid values.*source prompt_uid"):
        gate.route_rollout_sample(
            _rollout_sample(source_batch),
            source_batch=source_batch,
            generated_batch=generated_batch,
        )


def test_extract_group_scores_fails_closed_when_success_score_is_missing():
    generated_batch = _generated_dataproto([0.0, 1.0], score_key="other_score")

    with pytest.raises(ValueError, match="success"):
        extract_group_scores(generated_batch, "success")


def test_assign_training_group_uid_and_prompt_uid_extraction_are_explicit_contracts():
    batch = _source_batch(["p0", "p0"])

    prompt_uid = extract_prompt_uid_from_generation_batch(batch)
    assign_training_group_uid(batch, "runtime_group")

    assert prompt_uid == "p0"
    assert batch.non_tensor_batch["prompt_uid"].tolist() == ["p0", "p0"]
    assert batch.non_tensor_batch["uid"].tolist() == ["runtime_group", "runtime_group"]
