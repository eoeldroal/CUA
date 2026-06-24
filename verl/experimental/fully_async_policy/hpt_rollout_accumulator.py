from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from verl.experimental.agent_loop.agent_loop import DeferredAgentLoopOutputs
from verl.protocol import DataProto


@dataclass(frozen=True)
class HptTrajectoryAttemptResult:
    """One completed or failed trajectory attempt from an HPT rollout group."""

    group_uid: str
    prompt_uid: str
    rollout_index: int
    payload: DataProto | DeferredAgentLoopOutputs | None
    failed: bool = False
    failure_reason: str | None = None


@dataclass(frozen=True)
class CompletedHptPromptGroup:
    """Prompt-level generated payload reconstructed from rollout.n attempts."""

    group_uid: str
    prompt_uid: str
    payload: DataProto | DeferredAgentLoopOutputs


@dataclass(frozen=True)
class FailedHptPromptGroup:
    """Prompt group that must be dropped before HPT gate and queue put."""

    group_uid: str
    prompt_uid: str
    failure_reason: str
    completed_attempts: int


@dataclass
class _OpenHptPromptGroup:
    group_uid: str
    prompt_uid: str
    rollout_n: int
    attempts: dict[int, DataProto | DeferredAgentLoopOutputs] = field(default_factory=dict)
    failed_reason: str | None = None
    failed_completed_attempts: int = 0

    @property
    def failed(self) -> bool:
        return self.failed_reason is not None

    @property
    def ready(self) -> bool:
        return not self.failed and len(self.attempts) == self.rollout_n


class HptPromptGroupAccumulator:
    """Collect one-row HPT trajectory attempts into prompt-level rollout groups."""

    def __init__(self, rollout_n: int) -> None:
        rollout_n = int(rollout_n)
        if rollout_n <= 0:
            raise ValueError(f"rollout_n must be positive, got {rollout_n}")
        self.rollout_n = rollout_n
        self._groups: dict[str, _OpenHptPromptGroup] = {}

    def add(self, result: HptTrajectoryAttemptResult) -> None:
        group_uid = _normalize_non_empty_string(result.group_uid, "group_uid")
        prompt_uid = _normalize_non_empty_string(result.prompt_uid, "prompt_uid")
        rollout_index = int(result.rollout_index)
        if rollout_index < 0 or rollout_index >= self.rollout_n:
            raise ValueError(
                f"rollout_index must be in [0, {self.rollout_n}), got {rollout_index} for group_uid={group_uid!r}"
            )

        group = self._groups.get(group_uid)
        if group is None:
            group = _OpenHptPromptGroup(group_uid=group_uid, prompt_uid=prompt_uid, rollout_n=self.rollout_n)
            self._groups[group_uid] = group
        elif group.prompt_uid != prompt_uid:
            raise ValueError(
                f"Mixed prompt_uid in group_uid={group_uid!r}: existing={group.prompt_uid!r}, got={prompt_uid!r}"
            )

        if group.failed:
            return

        if rollout_index in group.attempts:
            raise ValueError(f"duplicate rollout_index={rollout_index} for group_uid={group_uid!r}")

        if result.failed:
            group.failed_completed_attempts = len(group.attempts)
            group.failed_reason = result.failure_reason or "attempt_failed"
            return

        if result.payload is None:
            raise ValueError(f"Non-failed attempt requires payload for group_uid={group_uid!r}")
        _validate_one_row_payload(result.payload, group_uid=group_uid, rollout_index=rollout_index)
        group.attempts[rollout_index] = result.payload

    def pop_ready(self) -> list[CompletedHptPromptGroup]:
        ready_group_uids = [group_uid for group_uid, group in self._groups.items() if group.ready]
        completed: list[CompletedHptPromptGroup] = []
        for group_uid in ready_group_uids:
            group = self._groups.pop(group_uid)
            ordered_payloads = [group.attempts[index] for index in range(self.rollout_n)]
            completed.append(
                CompletedHptPromptGroup(
                    group_uid=group.group_uid,
                    prompt_uid=group.prompt_uid,
                    payload=_concat_attempt_payloads(ordered_payloads),
                )
            )
        return completed

    def pop_failed(self) -> list[FailedHptPromptGroup]:
        failed_group_uids = [group_uid for group_uid, group in self._groups.items() if group.failed]
        failed: list[FailedHptPromptGroup] = []
        for group_uid in failed_group_uids:
            group = self._groups.pop(group_uid)
            failed.append(
                FailedHptPromptGroup(
                    group_uid=group.group_uid,
                    prompt_uid=group.prompt_uid,
                    failure_reason=group.failed_reason or "attempt_failed",
                    completed_attempts=group.failed_completed_attempts,
                )
            )
        return failed

    def stranded_count(self) -> int:
        return sum(len(group.attempts) for group in self._groups.values() if not group.failed and not group.ready)

    def open_group_count(self) -> int:
        return sum(1 for group in self._groups.values() if not group.failed)

    def stored_attempt_count(self) -> int:
        return sum(len(group.attempts) for group in self._groups.values() if not group.failed)

    def completed_attempt_storage_count(self, *, queue_size: int) -> int:
        queue_size = int(queue_size)
        if queue_size < 0:
            raise ValueError(f"queue_size must be non-negative, got {queue_size}")
        return queue_size * self.rollout_n + self.stored_attempt_count()

    def has_completed_attempt_storage_capacity(self, *, queue_size: int, max_completed_prompt_groups: int) -> bool:
        max_completed_prompt_groups = int(max_completed_prompt_groups)
        if max_completed_prompt_groups <= 0:
            raise ValueError(f"max_completed_prompt_groups must be positive, got {max_completed_prompt_groups}")
        return self.completed_attempt_storage_count(queue_size=queue_size) < max_completed_prompt_groups * self.rollout_n


def _normalize_non_empty_string(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string, got {type(value)!r}")
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    return value


def _validate_one_row_payload(
    payload: DataProto | DeferredAgentLoopOutputs,
    *,
    group_uid: str,
    rollout_index: int,
) -> None:
    if isinstance(payload, DataProto):
        if len(payload) != 1:
            raise ValueError(
                f"DataProto attempt payload must contain exactly one row for group_uid={group_uid!r}, "
                f"rollout_index={rollout_index}, got {len(payload)}"
            )
        return

    if isinstance(payload, DeferredAgentLoopOutputs):
        if len(payload.raw_outputs) != 1:
            raise ValueError(
                "Deferred attempt payload must contain exactly one raw output for "
                f"group_uid={group_uid!r}, rollout_index={rollout_index}, got {len(payload.raw_outputs)}"
            )
        for key, value in payload.input_non_tensor_batch.items():
            if len(value) != 1:
                raise ValueError(
                    "Deferred attempt input_non_tensor_batch values must be one-row arrays for "
                    f"group_uid={group_uid!r}, rollout_index={rollout_index}, key={key!r}, got len={len(value)}"
                )
        return

    raise TypeError(f"Unsupported attempt payload type: {type(payload)!r}")


def _concat_attempt_payloads(
    payloads: list[DataProto | DeferredAgentLoopOutputs],
) -> DataProto | DeferredAgentLoopOutputs:
    first = payloads[0]
    if isinstance(first, DataProto):
        if not all(isinstance(payload, DataProto) for payload in payloads):
            raise TypeError("Cannot mix DataProto and DeferredAgentLoopOutputs inside one HPT prompt group.")
        return _concat_dataproto_payloads(payloads)

    if isinstance(first, DeferredAgentLoopOutputs):
        if not all(isinstance(payload, DeferredAgentLoopOutputs) for payload in payloads):
            raise TypeError("Cannot mix DeferredAgentLoopOutputs and DataProto inside one HPT prompt group.")
        return _concat_deferred_payloads(payloads)

    raise TypeError(f"Unsupported attempt payload type: {type(first)!r}")


def _concat_dataproto_payloads(payloads: list[DataProto]) -> DataProto:
    output = DataProto.concat(payloads)
    output.meta_info["metrics"] = _collect_agent_loop_metrics(payloads)
    return output


def _collect_agent_loop_metrics(payloads: list[DataProto]) -> list[dict[str, Any]]:
    merged_metrics: list[dict[str, Any]] = []

    for payload in payloads:
        metrics = payload.meta_info.get("metrics")
        if metrics is None:
            raise ValueError("DataProto HPT trajectory attempt is missing metrics.")
        payload_row_count = len(payload)
        if isinstance(metrics, list):
            if len(metrics) != payload_row_count:
                raise ValueError(
                    "DataProto metrics row count must match payload row count: "
                    f"metrics={len(metrics)} rows={payload_row_count}"
                )
            for item in metrics:
                if not isinstance(item, dict):
                    raise TypeError(f"DataProto metrics list items must be dicts, got {type(item)!r}")
                merged_metrics.append(dict(item))
            continue
        if isinstance(metrics, dict):
            rows = _metrics_dict_to_rows(metrics)
            if len(rows) != payload_row_count:
                raise ValueError(
                    "DataProto metrics row count must match payload row count: "
                    f"metrics={len(rows)} rows={payload_row_count}"
                )
            merged_metrics.extend(rows)
            continue
        raise TypeError(f"DataProto metrics must be a list of dicts or a dict, got {type(metrics)!r}")

    return merged_metrics


def _metrics_dict_to_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    if not metrics:
        return []
    values = list(metrics.values())
    if not all(isinstance(value, list) for value in values):
        return [dict(metrics)]

    row_count = len(values[0])
    if any(len(value) != row_count for value in values):
        raise ValueError("DataProto metrics dict-of-lists must have equal-length values.")
    return [{key: value[index] for key, value in metrics.items()} for index in range(row_count)]


def _concat_deferred_payloads(payloads: list[DeferredAgentLoopOutputs]) -> DeferredAgentLoopOutputs:
    validate = payloads[0].validate
    keys = set(payloads[0].input_non_tensor_batch)
    raw_outputs: list[Any] = []
    input_non_tensor_batch: dict[str, list[np.ndarray]] = {key: [] for key in keys}

    for payload in payloads:
        if payload.validate != validate:
            raise ValueError("Cannot merge DeferredAgentLoopOutputs with mixed validate flags.")
        if set(payload.input_non_tensor_batch) != keys:
            raise ValueError(
                "Cannot merge DeferredAgentLoopOutputs with different input_non_tensor_batch keys: "
                f"expected={sorted(keys)}, got={sorted(payload.input_non_tensor_batch)}"
            )
        raw_outputs.extend(payload.raw_outputs)
        for key in keys:
            input_non_tensor_batch[key].append(payload.input_non_tensor_batch[key])

    return DeferredAgentLoopOutputs(
        raw_outputs=raw_outputs,
        input_non_tensor_batch={key: np.concatenate(values, axis=0) for key, values in input_non_tensor_batch.items()},
        validate=validate,
    )
