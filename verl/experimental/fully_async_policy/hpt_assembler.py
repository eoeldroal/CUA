from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopWorker,
    DeferredAgentLoopOutputs,
    _get_rollout_and_model_config,
)
from verl.experimental.fully_async_policy.hpt_config import AsyncHptConfig, validate_async_hpt_config
from verl.experimental.fully_async_policy.hpt_gate import HptRouteMetadata
from verl.experimental.fully_async_policy.hpt_payload import HptSftPayload, HptTauToAgentLoopOutputAdapter
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import RolloutConfig


class _HptAgentLoopMaterializer(AgentLoopWorker):
    """Minimal AgentLoopWorker shell for trainer-side HPT materialization."""

    def __init__(self, config, tokenizer, processor):
        rollout_config, _model_config = _get_rollout_and_model_config(config)
        self.rollout_config = omega_conf_to_dataclass(rollout_config, RolloutConfig)
        self.tokenizer = tokenizer
        self.processor = processor
        self.reward_loop_worker_handles = None
        self.distillation_enabled = False
        self.teacher_server_manager = None

    def _compute_multi_modal_inputs(self, output, input_ids) -> dict[str, torch.Tensor]:
        cached = output.extra_fields.pop("hpt_multi_modal_inputs", None)
        if cached is None:
            return super()._compute_multi_modal_inputs(output, input_ids)

        multi_modal_inputs = dict(cached)
        image_grid_thw = multi_modal_inputs.get("image_grid_thw")
        if image_grid_thw is not None and "images_seqlens" not in multi_modal_inputs:
            if not isinstance(image_grid_thw, torch.Tensor):
                image_grid_thw = torch.as_tensor(image_grid_thw)
                multi_modal_inputs["image_grid_thw"] = image_grid_thw
            multi_modal_inputs["images_seqlens"] = torch.repeat_interleave(
                image_grid_thw[:, 1] * image_grid_thw[:, 2],
                image_grid_thw[:, 0],
            )
        return multi_modal_inputs

    def _should_require_response_logprobs(self, input_non_tensor_batch: dict | None = None) -> bool:
        extra_infos = input_non_tensor_batch.get("extra_info") if input_non_tensor_batch else None
        is_sft_materialization = (
            extra_infos is not None
            and all(isinstance(info, dict) and info.get("hpt_route") == "sft" for info in extra_infos)
        )
        if is_sft_materialization:
            return False
        return super()._should_require_response_logprobs(input_non_tensor_batch)


class HptBatchAssembler:
    """Turn routed HPT rollout samples into learner-consumable DataProto rows."""

    def __init__(self, *, config, tokenizer, processor=None):
        self.config = config
        self.hpt_config: AsyncHptConfig = validate_async_hpt_config(config)
        if not self.hpt_config.enabled:
            raise ValueError("HptBatchAssembler requires async_hpt.enabled=true.")
        self.tokenizer = tokenizer
        self.processor = processor
        self.adapter = HptTauToAgentLoopOutputAdapter(
            tokenizer=tokenizer,
            processor=processor,
            tools=_load_hpt_tool_schemas_from_config(config),
        )
        self._materializer: _HptAgentLoopMaterializer | None = None

    def materialize_rollout_sample(self, rollout_sample) -> DataProto:
        route = self._require_route(rollout_sample)
        if route.is_sft:
            return self._materialize_sft_payload(rollout_sample.full_batch, route)
        return self._materialize_rl_payload(rollout_sample.full_batch)

    def normalize_hpt_training_batch(self, batch: DataProto, route: HptRouteMetadata) -> DataProto:
        if not isinstance(batch, DataProto):
            raise TypeError(f"HPT assembly expected DataProto after materialization, got {type(batch)!r}")
        if batch.batch is None:
            raise ValueError("HPT assembly requires tensor batch data.")

        self._ensure_repeated_non_tensor(batch, "uid", self._training_uid(route))
        self._ensure_repeated_non_tensor(batch, "prompt_uid", route.prompt_uid)
        self._ensure_repeated_non_tensor(batch, "hpt_group_uid", route.group_uid)
        self._ensure_repeated_non_tensor(batch, "hpt_route_is_sft", bool(route.is_sft))
        self._ensure_repeated_non_tensor(batch, "hpt_missing_tau", bool(route.missing_tau))
        self._ensure_repeated_non_tensor(batch, "hpt_success_probability", float(route.success_probability))
        self._ensure_extra_info_prompt_uid(batch, route.prompt_uid)
        self._normalize_non_tensor_arrays(batch)

        response_mask = self._require_response_mask(batch)
        batch_size = int(response_mask.shape[0])
        if route.is_sft:
            if batch_size != 1:
                raise ValueError(f"HPT SFT route expects one materialized row, got {batch_size}.")
            self._normalize_sft_tensors(batch, response_mask)
            seq_weight = 1.0
            is_sft = True
            length_divisor = response_mask.sum(dim=-1).to(torch.float32)
        else:
            self._normalize_rl_tensors(batch, response_mask, route)
            seq_weight = self.hpt_config.alpha / float(route.total_count)
            is_sft = False
            length_divisor = torch.full(
                (batch_size,),
                float(response_mask.shape[-1]),
                dtype=torch.float32,
                device=response_mask.device,
            )

        if (length_divisor <= 0).any():
            bad_rows = (length_divisor <= 0).nonzero(as_tuple=True)[0].tolist()
            raise ValueError(f"HPT length divisor must be positive; bad rows={bad_rows}.")

        batch.batch["hpt_is_sft"] = torch.full(
            (batch_size,),
            is_sft,
            dtype=torch.bool,
            device=response_mask.device,
        )
        batch.batch["hpt_seq_weight"] = torch.full(
            (batch_size,),
            float(seq_weight),
            dtype=torch.float32,
            device=response_mask.device,
        )
        batch.batch["hpt_length_divisor"] = length_divisor
        batch.batch["hpt_loss_denominator"] = torch.ones(
            batch_size,
            dtype=torch.float32,
            device=response_mask.device,
        )
        return batch

    def normalize_mixed_schema(self, batches: list[DataProto]) -> None:
        if not batches:
            return

        tensor_keys = set().union(*(set(batch.batch.keys()) for batch in batches if batch.batch is not None))
        for batch in batches:
            missing_tensor_keys = tensor_keys - set(batch.batch.keys())
            if missing_tensor_keys:
                raise ValueError(
                    "HPT mixed tensor schema mismatch before concat. "
                    f"Missing tensor keys {sorted(missing_tensor_keys)} cannot be safely defaulted."
                )

        non_tensor_keys = set().union(*(set(batch.non_tensor_batch.keys()) for batch in batches))
        for batch in batches:
            batch_size = len(batch)
            for key in non_tensor_keys - set(batch.non_tensor_batch.keys()):
                batch.non_tensor_batch[key] = self._default_non_tensor_array(key, batch_size)
            self._normalize_non_tensor_arrays(batch)

    def finalize_loss_denominator(self, batch: DataProto) -> DataProto:
        if "hpt_seq_weight" not in batch.batch:
            raise ValueError("HPT batch is missing hpt_seq_weight before denominator finalization.")
        denominator = float(batch.batch["hpt_seq_weight"].sum().item())
        if denominator <= 0:
            raise ValueError("HPT loss denominator must be positive before padding.")
        batch.batch["hpt_loss_denominator"] = torch.full_like(batch.batch["hpt_seq_weight"], denominator)
        return batch

    def _materialize_sft_payload(self, payload: Any, route: HptRouteMetadata) -> DataProto:
        if not isinstance(payload, HptSftPayload):
            raise TypeError(f"HPT SFT route requires HptSftPayload, got {type(payload)!r}.")
        if payload.prompt_uid != route.prompt_uid:
            raise ValueError(
                "HPT SFT payload prompt_uid does not match route metadata: "
                f"payload={payload.prompt_uid!r} route={route.prompt_uid!r}."
            )

        output = self.adapter.to_agent_loop_output(payload)
        output.extra_fields["min_global_steps"] = 0
        output.extra_fields["max_global_steps"] = 0
        input_non_tensor_batch = {
            "raw_prompt": _object_array([payload.messages]),
            "uid": np.array([self._training_uid(route)], dtype=object),
            "prompt_uid": np.array([route.prompt_uid], dtype=object),
            "index": np.array([route.prompt_uid], dtype=object),
            "extra_info": np.array([{"prompt_uid": route.prompt_uid, "hpt_route": "sft"}], dtype=object),
            "min_global_steps": np.array([0], dtype=object),
            "max_global_steps": np.array([0], dtype=object),
        }
        return self._get_materializer().materialize_raw_outputs_sync(
            [output],
            input_non_tensor_batch,
            validate=True,
        )

    def _materialize_rl_payload(self, payload: Any) -> DataProto:
        if isinstance(payload, DeferredAgentLoopOutputs):
            return self._get_materializer().materialize_raw_outputs_sync(
                payload.raw_outputs,
                payload.input_non_tensor_batch,
                validate=payload.validate,
            )
        if isinstance(payload, DataProto):
            return payload
        raise TypeError(
            "HPT RL route requires DataProto or DeferredAgentLoopOutputs, "
            f"got {type(payload)!r}."
        )

    def _normalize_sft_tensors(self, batch: DataProto, response_mask: torch.Tensor) -> None:
        batch.batch["rollout_log_probs"] = torch.zeros_like(response_mask, dtype=torch.float32)
        rm_scores = torch.zeros_like(response_mask, dtype=torch.float32)
        supervised = response_mask > 0
        for row_idx in range(response_mask.shape[0]):
            supervised_positions = supervised[row_idx].nonzero(as_tuple=True)[0]
            if supervised_positions.numel() <= 0:
                raise ValueError(f"HPT SFT row {row_idx} has no supervised response tokens.")
            rm_scores[row_idx, supervised_positions[-1]] = float(self.hpt_config.beta)
        batch.batch["rm_scores"] = rm_scores

    def _normalize_rl_tensors(self, batch: DataProto, response_mask: torch.Tensor, route: HptRouteMetadata) -> None:
        for key in ("rollout_log_probs", "rm_scores"):
            if key not in batch.batch:
                raise ValueError(f"HPT RL route requires batch tensor field {key!r}.")
            if tuple(batch.batch[key].shape) != tuple(response_mask.shape):
                raise ValueError(
                    f"HPT RL field {key!r} shape {tuple(batch.batch[key].shape)} "
                    f"does not match response_mask shape {tuple(response_mask.shape)}."
                )

        self._validate_repeated_non_tensor(batch, "uid", route.group_uid)
        self._validate_repeated_non_tensor(batch, "prompt_uid", route.prompt_uid)
        self._validate_integer_non_tensor(batch, "min_global_steps")
        self._validate_integer_non_tensor(batch, "max_global_steps")

    def _require_route(self, rollout_sample) -> HptRouteMetadata:
        route = getattr(rollout_sample, "hpt_route", None)
        if route is None:
            raise ValueError(f"RolloutSample {getattr(rollout_sample, 'sample_id', '<unknown>')!r} has no hpt_route.")
        if isinstance(route, HptRouteMetadata):
            return route
        return HptRouteMetadata.model_validate(route)

    def _require_response_mask(self, batch: DataProto) -> torch.Tensor:
        if "response_mask" not in batch.batch:
            raise ValueError("HPT batch is missing response_mask.")
        response_mask = batch.batch["response_mask"]
        if response_mask.dim() != 2:
            raise ValueError(f"HPT response_mask must be rank 2, got rank {response_mask.dim()}.")
        if (response_mask.sum(dim=-1) <= 0).any():
            bad_rows = (response_mask.sum(dim=-1) <= 0).nonzero(as_tuple=True)[0].tolist()
            raise ValueError(f"HPT batch has rows with no supervised response tokens: {bad_rows}.")
        return response_mask

    def _get_materializer(self) -> _HptAgentLoopMaterializer:
        if self._materializer is None:
            self._materializer = _HptAgentLoopMaterializer(
                config=self.config,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
        return self._materializer

    @staticmethod
    def _training_uid(route: HptRouteMetadata) -> str:
        return f"sft_{route.group_uid}" if route.is_sft else route.group_uid

    @staticmethod
    def _ensure_repeated_non_tensor(batch: DataProto, key: str, value: Any) -> None:
        if key in batch.non_tensor_batch:
            HptBatchAssembler._validate_repeated_non_tensor(batch, key, value)
            return
        batch.non_tensor_batch[key] = np.array([value] * len(batch), dtype=object)

    @staticmethod
    def _validate_repeated_non_tensor(batch: DataProto, key: str, value: Any) -> None:
        values = batch.non_tensor_batch.get(key)
        if values is None:
            raise ValueError(f"HPT batch is missing non_tensor_batch[{key!r}].")
        for row_idx, row_value in enumerate(values.tolist()):
            normalized = row_value.item() if isinstance(row_value, np.generic) else row_value
            if normalized != value:
                raise ValueError(
                    f"HPT non_tensor_batch[{key!r}] row {row_idx}={normalized!r} "
                    f"does not match expected {value!r}."
                )

    @staticmethod
    def _validate_integer_non_tensor(batch: DataProto, key: str) -> None:
        values = batch.non_tensor_batch.get(key)
        if values is None:
            raise ValueError(f"HPT RL batch is missing non_tensor_batch[{key!r}].")
        for row_idx, value in enumerate(values.tolist()):
            value = value.item() if isinstance(value, np.generic) else value
            if not isinstance(value, Integral):
                raise ValueError(f"HPT non_tensor_batch[{key!r}] row {row_idx} must be an integer, got {value!r}.")

    @staticmethod
    def _ensure_extra_info_prompt_uid(batch: DataProto, prompt_uid: str) -> None:
        if "extra_info" not in batch.non_tensor_batch:
            batch.non_tensor_batch["extra_info"] = np.array([{"prompt_uid": prompt_uid} for _ in range(len(batch))])
            return

        updated = []
        for value in batch.non_tensor_batch["extra_info"].tolist():
            item = dict(value) if isinstance(value, dict) else {}
            existing_prompt_uid = item.get("prompt_uid")
            if existing_prompt_uid is not None and existing_prompt_uid != prompt_uid:
                raise ValueError(
                    "HPT extra_info prompt_uid does not match route metadata: "
                    f"extra_info={existing_prompt_uid!r} route={prompt_uid!r}."
                )
            item["prompt_uid"] = prompt_uid
            updated.append(item)
        batch.non_tensor_batch["extra_info"] = np.array(updated, dtype=object)

    @staticmethod
    def _normalize_non_tensor_arrays(batch: DataProto) -> None:
        for key, value in list(batch.non_tensor_batch.items()):
            if isinstance(value, np.ndarray):
                if value.shape[0] != len(batch):
                    raise ValueError(
                        f"HPT non_tensor_batch[{key!r}] length {value.shape[0]} does not match batch size {len(batch)}."
                    )
                continue
            array = np.array(value, dtype=object)
            if array.shape[0] != len(batch):
                raise ValueError(
                    f"HPT non_tensor_batch[{key!r}] length {array.shape[0]} does not match batch size {len(batch)}."
                )
            batch.non_tensor_batch[key] = array

    @staticmethod
    def _default_non_tensor_array(key: str, batch_size: int) -> np.ndarray:
        if key in {"processing_times", "tool_calls_times"}:
            return np.zeros(batch_size, dtype=float)
        if key in {"min_global_steps", "max_global_steps"}:
            return np.zeros(batch_size, dtype=object)
        if key == "tool_parse_error_retry_count":
            return np.zeros(batch_size, dtype=object)
        if key == "extra_info":
            return np.array([{} for _ in range(batch_size)], dtype=object)
        return np.array([None] * batch_size, dtype=object)


def _object_array(values: list[Any]) -> np.ndarray:
    array = np.empty(len(values), dtype=object)
    for idx, value in enumerate(values):
        array[idx] = value
    return array


def _load_hpt_tool_schemas_from_config(config) -> list[dict[str, Any]] | None:
    tool_config_path = OmegaConf.select(
        config,
        "actor_rollout_ref.rollout.multi_turn.tool_config_path",
        default=None,
    )
    if not tool_config_path:
        return None

    path = Path(str(tool_config_path)).expanduser()
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    tools = payload.get("tools") or []
    return [dict(tool["tool_schema"]) for tool in tools if "tool_schema" in tool]
