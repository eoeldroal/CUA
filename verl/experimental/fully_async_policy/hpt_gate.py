from __future__ import annotations

from numbers import Real
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from verl.experimental.agent_loop.agent_loop import DeferredAgentLoopOutputs
from verl.experimental.fully_async_policy.hpt_config import AsyncHptConfig, validate_async_hpt_config
from verl.experimental.fully_async_policy.hpt_payload import HptSftPayload, HptTauStore
from verl.protocol import DataProto


class HptRouteMetadata(BaseModel):
    """Route decision attached to a RolloutSample before queue insertion."""

    model_config = ConfigDict(extra="forbid")

    is_sft: bool
    prompt_uid: str = Field(min_length=1)
    group_uid: str = Field(min_length=1)
    missing_tau: bool = False
    success_probability: float = Field(ge=0.0, le=1.0)
    success_count: int = Field(ge=0)
    total_count: int = Field(gt=0)
    gamma: float = Field(ge=0.0, le=1.0)
    success_threshold: float
    success_score_key: str = Field(min_length=1)

    @field_validator("prompt_uid", "group_uid", "success_score_key")
    @classmethod
    def _strip_non_empty_string(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value must not be empty")
        return value


def build_hpt_rollout_gate(config) -> HptRolloutGate | None:
    """Build the rollouter-side HPT gate from the fully async config."""

    hpt_config = validate_async_hpt_config(config)
    if not hpt_config.enabled:
        return None

    tau_store = HptTauStore.from_parquet(hpt_config.tau_dataset_path, messages_key=hpt_config.tau_messages_key)
    rollout_n = int(config.actor_rollout_ref.rollout.n)
    return HptRolloutGate(config=hpt_config, tau_store=tau_store, rollout_n=rollout_n)


class HptRolloutGate:
    """Decide whether a generated rollout group should enter the queue as RL or tau* SFT."""

    def __init__(self, *, config: AsyncHptConfig, tau_store: HptTauStore, rollout_n: int):
        if rollout_n <= 0:
            raise ValueError(f"rollout_n must be positive, got {rollout_n}")
        self.config = config
        self.tau_store = tau_store
        self.rollout_n = int(rollout_n)
        self.num_sft_routed = 0
        self.num_rl_routed = 0
        self.missing_tau_count = 0

    def route_rollout_sample(
        self,
        rollout_sample,
        *,
        source_batch: DataProto,
        generated_batch: DataProto | DeferredAgentLoopOutputs,
        group_uid: str | None = None,
    ) -> HptRouteMetadata:
        group_uid = group_uid or f"uid_{rollout_sample.sample_id}"
        prompt_uid = extract_prompt_uid_from_generation_batch(source_batch)
        assign_training_group_uid(generated_batch, group_uid)
        ensure_generated_prompt_uid(generated_batch, prompt_uid)

        scores = extract_group_scores(generated_batch, self.config.success_score_key)
        if len(scores) != self.rollout_n:
            raise ValueError(
                "HPT rollout gate expected "
                f"{self.rollout_n} scores for sample_id={rollout_sample.sample_id!r}, got {len(scores)}"
            )

        success_count = sum(score > self.config.success_threshold for score in scores)
        success_probability = success_count / len(scores)

        if success_probability <= self.config.gamma:
            tau_payload = self.tau_store.get(prompt_uid)
            if tau_payload is None:
                self.missing_tau_count += 1
                if self.config.fail_on_missing_tau:
                    raise ValueError(
                        f"Missing tau* for prompt_uid={prompt_uid!r} after SFT route was selected."
                    )
                route = self._make_route(
                    is_sft=False,
                    missing_tau=True,
                    prompt_uid=prompt_uid,
                    group_uid=group_uid,
                    success_probability=success_probability,
                    success_count=success_count,
                    total_count=len(scores),
                )
                rollout_sample.full_batch = generated_batch
                rollout_sample.hpt_route = route
                self.num_rl_routed += 1
                print(
                    "[HptRolloutGate] Missing tau*; falling back to RL route "
                    f"prompt_uid={prompt_uid!r} group_uid={group_uid!r}"
                )
                return route

            route = self._make_route(
                is_sft=True,
                missing_tau=False,
                prompt_uid=prompt_uid,
                group_uid=group_uid,
                success_probability=success_probability,
                success_count=success_count,
                total_count=len(scores),
            )
            rollout_sample.full_batch = tau_payload
            rollout_sample.hpt_route = route
            self.num_sft_routed += 1
            return route

        route = self._make_route(
            is_sft=False,
            missing_tau=False,
            prompt_uid=prompt_uid,
            group_uid=group_uid,
            success_probability=success_probability,
            success_count=success_count,
            total_count=len(scores),
        )
        rollout_sample.full_batch = generated_batch
        rollout_sample.hpt_route = route
        self.num_rl_routed += 1
        return route

    def _make_route(
        self,
        *,
        is_sft: bool,
        missing_tau: bool,
        prompt_uid: str,
        group_uid: str,
        success_probability: float,
        success_count: int,
        total_count: int,
    ) -> HptRouteMetadata:
        return HptRouteMetadata(
            is_sft=is_sft,
            prompt_uid=prompt_uid,
            group_uid=group_uid,
            missing_tau=missing_tau,
            success_probability=success_probability,
            success_count=success_count,
            total_count=total_count,
            gamma=self.config.gamma,
            success_threshold=self.config.success_threshold,
            success_score_key=self.config.success_score_key,
        )

    def statistics(self) -> dict[str, int]:
        return {
            "hpt/num_sft_routed": self.num_sft_routed,
            "hpt/num_rl_routed": self.num_rl_routed,
            "hpt/missing_tau_count": self.missing_tau_count,
        }


def assign_training_group_uid(payload: DataProto | DeferredAgentLoopOutputs, group_uid: str) -> None:
    """Assign the runtime training group uid used by GRPO/PPO grouping."""

    group_uid = _normalize_non_empty_string(group_uid, field_name="group_uid")
    if isinstance(payload, DeferredAgentLoopOutputs):
        payload.input_non_tensor_batch["uid"] = np.array([group_uid] * len(payload.raw_outputs), dtype=object)
        return

    if isinstance(payload, DataProto):
        payload.non_tensor_batch["uid"] = np.array([group_uid] * len(payload), dtype=object)
        return

    raise TypeError(f"Unsupported generated payload type for uid assignment: {type(payload)!r}")


def ensure_generated_prompt_uid(payload: DataProto | DeferredAgentLoopOutputs, prompt_uid: str) -> None:
    """Ensure routed RL payload keeps the source prompt_uid for HPT debugging and fallback assembly."""

    prompt_uid = _normalize_prompt_uid(prompt_uid)
    if isinstance(payload, DeferredAgentLoopOutputs):
        _set_or_validate_repeated_non_tensor_value(
            payload.input_non_tensor_batch,
            key="prompt_uid",
            value=prompt_uid,
            expected_len=len(payload.raw_outputs),
        )
        return

    if isinstance(payload, DataProto):
        _set_or_validate_repeated_non_tensor_value(
            payload.non_tensor_batch,
            key="prompt_uid",
            value=prompt_uid,
            expected_len=len(payload),
        )
        return

    raise TypeError(f"Unsupported generated payload type for prompt_uid assignment: {type(payload)!r}")


def extract_prompt_uid_from_generation_batch(batch: DataProto) -> str:
    """Read the source prompt_uid before rollout output overwrites runtime uid."""

    if not isinstance(batch, DataProto):
        raise TypeError(f"source_batch must be DataProto, got {type(batch)!r}")
    values = batch.non_tensor_batch.get("prompt_uid")
    if values is None:
        raise ValueError("HPT routing requires source batch non_tensor_batch['prompt_uid'].")
    if not isinstance(values, np.ndarray):
        raise ValueError(f"prompt_uid must be stored as np.ndarray, got {type(values)!r}")
    if len(values) == 0:
        raise ValueError("HPT routing requires at least one prompt_uid value.")

    prompt_uids = [_normalize_prompt_uid(value) for value in values.tolist()]
    unique_prompt_uids = sorted(set(prompt_uids))
    if len(unique_prompt_uids) != 1:
        raise ValueError(
            "HPT routing expects one RolloutSample to contain rows from the same prompt_uid; "
            f"got {unique_prompt_uids}"
        )
    return unique_prompt_uids[0]


def extract_group_scores(payload: DataProto | DeferredAgentLoopOutputs, success_score_key: str) -> list[float]:
    """Extract one scalar success score per rollout row from generated RL output."""

    success_score_key = _normalize_non_empty_string(success_score_key, field_name="success_score_key")
    if isinstance(payload, DeferredAgentLoopOutputs):
        return [
            _normalize_score(
                _extract_score_from_mapping(output.extra_fields, success_score_key),
                key=success_score_key,
                row_index=row_index,
            )
            for row_index, output in enumerate(payload.raw_outputs)
        ]

    if isinstance(payload, DataProto):
        if success_score_key in payload.non_tensor_batch:
            return [
                _normalize_score(value, key=success_score_key, row_index=row_index)
                for row_index, value in enumerate(payload.non_tensor_batch[success_score_key].tolist())
            ]

        for container_key in ("reward_extra_info", "extra_info"):
            if container_key not in payload.non_tensor_batch:
                continue
            return [
                _normalize_score(
                    _extract_score_from_mapping(mapping, success_score_key),
                    key=success_score_key,
                    row_index=row_index,
                )
                for row_index, mapping in enumerate(payload.non_tensor_batch[container_key].tolist())
            ]

        raise ValueError(
            f"HPT routing could not find success score key {success_score_key!r} in generated DataProto."
        )

    raise TypeError(f"Unsupported generated payload type for score extraction: {type(payload)!r}")


def _set_or_validate_repeated_non_tensor_value(
    non_tensor_batch: dict[str, np.ndarray],
    *,
    key: str,
    value: str,
    expected_len: int,
) -> None:
    existing = non_tensor_batch.get(key)
    if existing is None:
        non_tensor_batch[key] = np.array([value] * expected_len, dtype=object)
        return
    if not isinstance(existing, np.ndarray):
        raise ValueError(f"{key} must be stored as np.ndarray, got {type(existing)!r}.")
    if len(existing) != expected_len:
        raise ValueError(f"{key} length {len(existing)} does not match expected length {expected_len}.")
    observed = [_normalize_prompt_uid(item) for item in existing.tolist()]
    if any(item != value for item in observed):
        raise ValueError(f"{key} values {sorted(set(observed))} do not match source prompt_uid {value!r}.")


def _extract_score_from_mapping(mapping: Any, success_score_key: str) -> Any:
    if isinstance(mapping, np.ndarray) and mapping.shape == ():
        mapping = mapping.item()
    if not isinstance(mapping, dict):
        raise ValueError(f"HPT routing expected score metadata dict, got {type(mapping)!r}.")
    if success_score_key in mapping:
        return mapping[success_score_key]

    for nested_key in ("reward_extra_info", "extra_info"):
        nested = mapping.get(nested_key)
        if isinstance(nested, dict) and success_score_key in nested:
            return nested[success_score_key]

    raise ValueError(f"HPT routing score metadata is missing key {success_score_key!r}.")


def _normalize_prompt_uid(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, str):
        raise ValueError(f"prompt_uid must be a string, got {type(value)!r}.")
    return _normalize_non_empty_string(value, field_name="prompt_uid")


def _normalize_non_empty_string(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value)!r}.")
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} must not be empty.")
    return value


def _normalize_score(value: Any, *, key: str, row_index: int) -> float:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"HPT routing score {key!r} row {row_index} must be scalar tensor.")
        value = value.item()
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(
            f"HPT routing score {key!r} row {row_index} must be a finite number, got {value!r}."
        )
    score = float(value)
    if not np.isfinite(score):
        raise ValueError(f"HPT routing score {key!r} row {row_index} must be finite, got {score!r}.")
    return score
