# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import multiprocessing
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pprint import pformat
from typing import Any

import httpx
import numpy as np
import ray
import torch
from omegaconf import OmegaConf

from verl.experimental.agent_loop.agent_loop import DeferredAgentLoopOutputs
from verl.experimental.agent_loop.web_osgym_protocol import WebOsGymRemoteError
from verl.experimental.fully_async_policy.detach_utils import (
    RolloutSample,
    ValidateMetrics,
    prepare_single_generation_data,
    safe_create_task,
)
from verl.experimental.fully_async_policy.hpt_gate import (
    assign_training_group_uid,
    build_hpt_rollout_gate,
    extract_prompt_uid_from_generation_batch,
)
from verl.experimental.fully_async_policy.hpt_rollout_accumulator import (
    FailedHptPromptGroup,
    HptPromptGroupAccumulator,
    HptTrajectoryAttemptResult,
)
from verl.experimental.fully_async_policy.message_queue import MessageQueueClient
from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.utils import Role, WorkerType
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.profiler import marked_timer
from verl.utils.tracking import ValidationGenerationsLogger


def _unwrap_read_timeout_failure(exc: Exception) -> httpx.ReadTimeout | None:
    if isinstance(exc, httpx.ReadTimeout):
        return exc

    as_instanceof_cause = getattr(exc, "as_instanceof_cause", None)
    if callable(as_instanceof_cause):
        try:
            cause = as_instanceof_cause()
        except Exception:
            return None
        if isinstance(cause, httpx.ReadTimeout):
            return cause
    return None


_DROPPABLE_WEB_OSGYM_ERROR_TYPES = {"TIMEOUT", "RETRYABLE", "UPSTREAM", "gateway_busy"}
_DROPPABLE_WEB_OSGYM_MESSAGE_MARKERS = ("Deadline exceeded", "Upstream request timed out")


def _web_osgym_failure_context_from_text(text: str) -> dict[str, Any] | None:
    if "Web/OSGym " not in text or " failed" not in text:
        return None

    error_type_match = re.search(r"error_type=([^,\s]+)", text)
    error_type = error_type_match.group(1) if error_type_match else None
    is_droppable = error_type in _DROPPABLE_WEB_OSGYM_ERROR_TYPES or any(
        marker in text for marker in _DROPPABLE_WEB_OSGYM_MESSAGE_MARKERS
    )
    if not is_droppable:
        return None

    op_match = re.search(r"Web/OSGym\s+([^\s]+)\s+failed", text)
    session_match = re.search(r"session_id=([^,\s]+)", text)
    message_match = re.search(r"message=(.*)", text)
    return {
        "op": op_match.group(1) if op_match else None,
        "session_id": session_match.group(1) if session_match else None,
        "error_type": error_type,
        "message": message_match.group(1) if message_match else None,
    }


def _unwrap_web_osgym_infra_failure(exc: Exception) -> dict[str, Any] | None:
    if isinstance(exc, WebOsGymRemoteError):
        context = _web_osgym_failure_context_from_text(str(exc))
        if context is not None:
            context.update(
                {
                    "op": exc.op,
                    "session_id": exc.session_id,
                    "task_id": exc.task_id,
                    "error_type": exc.error_type,
                    "message": exc.message,
                }
            )
        return context

    as_instanceof_cause = getattr(exc, "as_instanceof_cause", None)
    if callable(as_instanceof_cause):
        try:
            cause = as_instanceof_cause()
        except Exception:
            cause = None
        if isinstance(cause, Exception):
            context = _unwrap_web_osgym_infra_failure(cause)
            if context is not None:
                return context

    return _web_osgym_failure_context_from_text(str(exc))


def _extract_rollout_sample_log_context(rollout_sample: RolloutSample) -> dict[str, Any]:
    def _first_value(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            first = value.reshape(-1)[0]
            return first.item() if isinstance(first, np.generic) else first
        if isinstance(value, (list, tuple)):
            return value[0] if value else None
        return value

    non_tensor_batch = getattr(getattr(rollout_sample, "full_batch", None), "non_tensor_batch", None)
    if not isinstance(non_tensor_batch, dict):
        return {}

    context = {}
    for key in ("task_id", "index", "uid"):
        if key in non_tensor_batch:
            context[key] = _first_value(non_tensor_batch[key])
    return context


def _has_infra_abort_marker(generated: Any) -> bool:
    non_tensor_batch = getattr(generated, "non_tensor_batch", None)
    if isinstance(non_tensor_batch, dict) and "infra_abort" in non_tensor_batch:
        values = np.asarray(non_tensor_batch["infra_abort"], dtype=object).reshape(-1)
        return any(bool(value) for value in values)

    raw_outputs = getattr(generated, "raw_outputs", None)
    if raw_outputs:
        return any(bool(getattr(output, "extra_fields", {}).get("infra_abort")) for output in raw_outputs)

    return False


def _extract_infra_abort_log_context(generated: Any) -> dict[str, Any]:
    non_tensor_batch = getattr(generated, "non_tensor_batch", None)
    if isinstance(non_tensor_batch, dict) and "infra_abort" in non_tensor_batch:
        values = np.asarray(non_tensor_batch["infra_abort"], dtype=object).reshape(-1)
        context: dict[str, Any] = {
            "rows": int(values.size),
            "abort_rows": int(sum(bool(value) for value in values)),
        }
        if "infra_abort_details" in non_tensor_batch:
            details = np.asarray(non_tensor_batch["infra_abort_details"], dtype=object).reshape(-1)
            first_detail = next((detail for detail in details if isinstance(detail, dict)), None)
            if first_detail is not None:
                context["first_abort_server_id"] = first_detail.get("server_id")
                context["first_abort_image_count"] = first_detail.get("image_count")
                context["first_abort_remote_generate_ms"] = first_detail.get("remote_generate_ms")
                context["first_abort_response_tokens"] = first_detail.get("response_token_count")
        return context

    raw_outputs = getattr(generated, "raw_outputs", None)
    if raw_outputs:
        abort_outputs = [output for output in raw_outputs if bool(getattr(output, "extra_fields", {}).get("infra_abort"))]
        context = {
            "rows": len(raw_outputs),
            "abort_rows": len(abort_outputs),
            "zero_response_abort_rows": sum(1 for output in abort_outputs if len(getattr(output, "response_ids", []) or []) == 0),
        }
        first_detail = None
        server_ids: list[Any] = []
        for output in abort_outputs:
            extra_fields = getattr(output, "extra_fields", {}) or {}
            detail = extra_fields.get("infra_abort_details")
            if first_detail is None and isinstance(detail, dict):
                first_detail = detail
            server_id = detail.get("server_id") if isinstance(detail, dict) else None
            if server_id is not None:
                server_ids.append(server_id)
        if server_ids:
            context["abort_server_ids"] = sorted({str(server_id) for server_id in server_ids})
        if first_detail is not None:
            context["first_abort_image_count"] = first_detail.get("image_count")
            context["first_abort_remote_generate_ms"] = first_detail.get("remote_generate_ms")
            context["first_abort_response_tokens"] = first_detail.get("response_token_count")
        return context

    return {}


@ray.remote(num_cpus=10, max_concurrency=100)
class FullyAsyncRollouter(SeparateRayPPOTrainer):
    """
    Asynchronous sample generator, responsible for continuously generating training samples
    and putting them into MessageQueue
    Based on the mature implementation improvements of OneStepOffRayTrainer
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        device_name=None,
    ):
        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine

        assert not self.hybrid_engine
        assert self.config.data.train_batch_size == 0, "train_batch_size must be zero"
        assert self.config.data.gen_batch_size == 1, "gen_batch_size must be one"
        assert self.config.async_training.staleness_threshold >= 0, "staleness_threshold must larger than 0"
        assert self.config.async_training.trigger_parameter_sync_step >= 1, (
            "trigger_parameter_sync_step must larger or equal than 1"
        )

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = False

        self.use_rm = False

        self.use_critic = False
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        self.ref_in_actor = False
        self.kl_ctrl_in_reward = False

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)

        # ==================== fully async config ====================

        print("[FullyAsyncRollouter] Creating datasets...")
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        self._validate_config()
        if self.config.async_training.use_trainer_do_validate:
            rollout_gpus = config.rollout.nnodes * config.rollout.n_gpus_per_node
            train_gpus = config.trainer.nnodes * config.trainer.n_gpus_per_node
            total_gpus = rollout_gpus + train_gpus
            print(f"[FullyAsyncRollouter] split before val_dataset total len: {len(val_dataset)}")
            split_dataset = val_dataset.split(total_gpus)
            rollout_val_dataset0 = split_dataset[:rollout_gpus]
            from torch.utils.data import ConcatDataset

            val_dataset = ConcatDataset(rollout_val_dataset0)
            print(f"[FullyAsyncRollouter] split after val_dataset total len: {len(val_dataset)}")
        print(f"[FullyAsyncRollouter] Rollouter _create_dataloader...\n{train_dataset}\n{val_dataset}")

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.total_rollout_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.rollout.total_rollout_steps is not None:
            self.total_rollout_steps = min(self.config.rollout.total_rollout_steps, self.total_rollout_steps)
        print(f"[FullyAsyncRollouter] Total rollout steps: {self.total_rollout_steps}")
        self.total_train_steps = None

        # Rollouter parameter configuration
        self.message_queue_client = None

        # Worker groups: rollout_wg is same to actor_rollout_wg
        self.rollout_wg = None
        self.actor_rollout_wg = None
        self.async_rollout_manager = None

        # Config
        self.staleness_threshold: float = config.async_training.get("staleness_threshold", 1)
        # required_samples use ppo_mini_batch_size*require_batches as the minimum number of samples.
        self.require_batches = config.async_training.require_batches
        self.required_samples = config.actor_rollout_ref.actor.ppo_mini_batch_size * self.require_batches
        self.max_required_samples = None
        self.max_completed_samples = None
        self.max_concurrent_samples = None
        self.max_concurrent_trajectory_attempts = None
        # queue size
        self.max_queue_size = None

        # Statistics
        self.total_generated_samples = 0
        self.completed_samples = 0
        self.staleness_samples = 0
        self.dropped_stale_samples = 0
        self.timeout_dropped_samples = 0
        self.processed_sample_count = 0
        # we start from step 1
        self.global_steps = 1
        self.idle_start_time = time.time()
        self.step_start_time = time.time()

        # Concurrency control
        # Modified by self.pause() or self._should_pause_generation()
        self.paused = False
        self.running = True

        # Add dataloader lock
        self.dataloader_lock = asyncio.Lock()

        # Initialize async queues
        self.pending_queue = asyncio.Queue(maxsize=128)
        self.active_tasks = set()

        cpu_cores = multiprocessing.cpu_count()
        # cpu case use cpu_cores; io case use cpu_cores*2
        self.validate_executor = ThreadPoolExecutor(max_workers=cpu_cores)
        self.validate_task = None
        self.hpt_rollout_gate = build_hpt_rollout_gate(config)
        rollout_n = int(self.config.actor_rollout_ref.rollout.n)
        self.hpt_rollout_accumulator = HptPromptGroupAccumulator(rollout_n=rollout_n)
        self.hpt_scheduler_groups: dict[str, dict[str, Any]] = {}
        self.hpt_closed_group_uids: set[str] = set()

    def _init_async_objects(self):
        # Initialize asyncio synchronization primitives.
        # `lock` protects shared state: paused / active_tasks / staleness_samples / timing fields.
        self.lock = asyncio.Lock()
        # `_resume_event` signals that the rollouter is currently running (paused == False).
        self._resume_event = asyncio.Event()
        self._resume_event.set()

    async def set_message_queue_client(self, message_queue_client: MessageQueueClient):
        """Set message queue client"""
        async with self.lock:
            self.message_queue_client = message_queue_client

    async def set_max_required_samples(self):
        async with self.lock:
            self.max_required_samples = int(
                self.required_samples
                * (self.staleness_threshold + 1)
                * self.config.async_training.trigger_parameter_sync_step
            )
            self.total_train_steps = int(
                self.total_rollout_steps
                / (self.required_samples * self.config.async_training.trigger_parameter_sync_step)
            )
            configured_completed_samples = self.config.async_training.get("max_completed_prompt_groups", None)
            if configured_completed_samples is None:
                self.max_completed_samples = self.max_required_samples
            else:
                self.max_completed_samples = int(configured_completed_samples)
                if self.max_completed_samples <= 0:
                    raise ValueError(
                        "async_training.max_completed_prompt_groups must be positive; "
                        f"got {self.max_completed_samples}."
                    )

            configured_inflight_samples = self.config.async_training.get("max_inflight_prompt_groups", None)
            if configured_inflight_samples is None:
                raise ValueError(
                    "async_training.max_inflight_prompt_groups must be set explicitly. "
                    "Fully async rollout capacity is now configured only with the prompt-group inflight cap."
                )
            self.max_concurrent_samples = int(configured_inflight_samples)
            if self.max_concurrent_samples <= 0:
                raise ValueError(
                    "async_training.max_inflight_prompt_groups must be positive; "
                    f"got {self.max_concurrent_samples}."
                )
            self.max_queue_size = self.max_completed_samples
            rollout_n = int(self.config.actor_rollout_ref.rollout.n)
            self.max_concurrent_trajectory_attempts = self.max_concurrent_samples * rollout_n

            print(
                f"[FullyAsyncRollouter] required_samples : {self.required_samples} "
                f"max_required_samples: {self.max_required_samples} "
                f"max_completed_samples: {self.max_completed_samples} "
                f"max_queue_size: {self.max_queue_size} "
                f"total_train_steps: {self.total_train_steps} "
                f"total_rollout_steps: {self.total_rollout_steps} "
                f"max_concurrent_samples: {self.max_concurrent_samples} "
                f"max_concurrent_trajectories: {self.max_concurrent_trajectory_attempts} "
            )

    def get_rollout_wg(self):
        """Get rollout worker group"""
        return self.rollout_wg

    def get_replicas(self):
        """Get rollout worker group"""
        return self.async_rollout_manager.rollout_replicas

    def get_max_queue_size(self):
        return self.max_queue_size

    def get_total_train_steps(self):
        return self.total_train_steps

    async def reset_staleness(self):
        """
        Reset staleness samples after parameter update.
        Returns timing_raw dictionary for metrics.
        """
        async with self.lock:
            self.paused = False
            # Wake the drain loop in _processor_worker so it can exit early and resume submitting
            # new samples to idle replicas instead of waiting for long-tail in-flight tasks.
            self._resume_event.set()
            # every time param change, reset staleness_samples
            queue_size = await self.message_queue_client.get_queue_size()
            self.completed_samples = queue_size
            self.staleness_samples = self.completed_samples
            timing_raw = {}
            rollout_version_time = max(time.time() - self.step_start_time, 1e-6)
            if self.idle_start_time > self.step_start_time:
                rollout_active_time = self.idle_start_time - self.step_start_time
                idle_ratio = 1 - rollout_active_time / rollout_version_time
            else:
                rollout_active_time = rollout_version_time
                idle_ratio = 0
            timing_raw["fully_async/rollouter/active_time"] = rollout_active_time
            timing_raw["fully_async/rollouter/version_time"] = rollout_version_time
            timing_raw["fully_async/rollouter/idle_ratio"] = idle_ratio

            print(
                f"[FullyAsyncRollouter][Public][reset_staleness] "
                f"reset staleness_samples to: {self.staleness_samples} "
                f"idle_ratio: {timing_raw['fully_async/rollouter/idle_ratio']:.4f}"
            )
            self.step_start_time = time.time()

        return timing_raw

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Capture validation generations to send back to trainer instead of logging directly.

        The rollouter process does not have an active wandb session, so we capture the
        sampled generations and return them via ValidateMetrics to the trainer for logging.
        """
        generations_to_log = self.config.trainer.log_val_generations
        if generations_to_log == 0:
            self._captured_val_generations = []
            return

        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])

        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        self._captured_val_generations = samples[:generations_to_log]

    def do_validate(self) -> ValidateMetrics:
        """Run validation and return metrics"""
        timing_raw = {}
        self._captured_val_generations = []
        with marked_timer("rollouter/validate_time", timing_raw, color="green"):
            val_metrics: dict = self._validate()
        return ValidateMetrics(
            timing_raw=timing_raw,
            metrics=val_metrics,
            val_generations=self._captured_val_generations,
        )

    async def save_checkpoint(self, local_global_step_folder: str):
        # WARNING!: Due to the asynchronous nature, there are some in-flight samples
        # (pending/cancel/result queue and message queue).
        # Therefore, directly saving the state of the dataloader will result in losing these
        # samples when resuming training.
        # TODO: Implement dataloader recovery without losing in-flight samples.
        from verl.utils.fs import local_mkdir_safe

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        async with self.dataloader_lock:
            dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        print(f"[FullyAsyncRollouter] Saved dataloader checkpoint to {dataloader_local_path}")

    def load_checkpoint(self):
        """Load checkpoint including dataloader state based on resume mode"""

        if self.config.trainer.resume_mode == "disable":
            print("[FullyAsyncRollouter] Resume mode is disabled, starting from scratch")
            return 0

        # Determine checkpoint folder path
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("[FullyAsyncRollouter] Load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)

            global_step_folder = find_latest_ckpt_path(checkpoint_folder)

        # Find and validate global_step_folder based on resume mode
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("[FullyAsyncRollouter] Training from scratch (no checkpoint found)")
                return 0
        elif self.config.trainer.resume_mode == "resume_path":
            assert isinstance(self.config.trainer.resume_from_path, str), (
                "[FullyAsyncRollouter] resume_from_path must be str type"
            )
            assert "global_step_" in self.config.trainer.resume_from_path, (
                "[FullyAsyncRollouter] resume_from_path must specify the global_steps"
            )
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                working_dir = os.getcwd()
                global_step_folder = os.path.join(working_dir, global_step_folder)
        else:
            raise ValueError(f"[FullyAsyncRollouter] Unknown resume_mode: {self.config.trainer.resume_mode}")

        print(f"[FullyAsyncRollouter] Loading checkpoint from: {global_step_folder}")

        # Extract and set global step
        trainer_global_steps = int(global_step_folder.split("global_step_")[-1])
        self.global_steps = (
            trainer_global_steps * self.required_samples * self.config.async_training.trigger_parameter_sync_step + 1
        )
        print(f"[FullyAsyncRollouter] Setting global_steps to {self.global_steps}")

        # Load dataloader state
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
            print(f"[FullyAsyncRollouter] Loaded dataloader state from {dataloader_local_path}")
        else:
            print(
                f"[FullyAsyncRollouter] Warning: No dataloader state found at {dataloader_local_path}, "
                f"will start from scratch"
            )

    def _validate_config(self):
        # Validate asynchronous training configuration
        if not hasattr(self.config, "async_training"):
            raise ValueError("[FullyAsyncRollouter] Missing async_training configuration")
        assert self.config.actor_rollout_ref.rollout.calculate_log_probs, "must rollout calculate log_probs"

    async def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self._init_async_objects()
        self._create_worker_classes()
        self._init_reward_loop()
        await self._init_async_rollout_manager()

    def _create_actor_rollout_classes(self):
        # Skip rollout creation and let agentloop handle it
        pass

    def _init_models(self):
        self.rollout_wg = self.all_wg[str(Role.Rollout)]
        self.rollout_wg.init_model()
        self.actor_rollout_wg = self.rollout_wg

    def _create_continuous_iterator(self):
        """
        Create a continuous data iterator across epoch
        """
        for epoch in range(self.config.trainer.total_epochs):
            iterator = iter(self.train_dataloader)
            for batch_dict in iterator:
                yield epoch, batch_dict

    async def _init_async_rollout_manager(self):
        # reward_loop_worker_handles becomes None when reward must be computed at batch level
        # instead of streaming per-sample during rollout.
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_worker_handles

        # create async rollout manager and request scheduler
        assert self.config.actor_rollout_ref.rollout.mode == "async"
        from verl.experimental.fully_async_policy.agent_loop import FullyAsyncAgentLoopManager

        self.async_rollout_mode = True
        self.async_rollout_manager = await FullyAsyncAgentLoopManager.create(
            config=self.config, worker_group=self.rollout_wg, reward_loop_worker_handles=reward_loop_worker_handles
        )

    # Add samples to the pending_queue
    async def _feed_samples(self):
        continuous_iterator = self._create_continuous_iterator()

        for epoch, batch_dict in continuous_iterator:
            # Similar to _prepare_generate_batch: Separate data
            full_batch = prepare_single_generation_data(batch_dict, self.config)
            full_batch.meta_info["global_steps"] = self.global_steps

            sample_id = f"sample_{epoch}_{self.global_steps}"

            rollout_sample = RolloutSample(
                full_batch=full_batch,
                sample_id=sample_id,
                epoch=epoch,
                rollout_status={},
            )

            await self.pending_queue.put(rollout_sample)

            # Check if have reached the last step
            if self.global_steps >= self.total_rollout_steps:
                print(
                    f"[FullyAsyncRollouter][Feed] "
                    f"Maximum count has been reached, stop adding new samples: "
                    f"{self.global_steps} >= {self.total_rollout_steps}"
                )
                break

            self.global_steps += 1

        # End signal
        await self.pending_queue.put(None)
        print(f"[FullyAsyncRollouter][Feed] Sample addition is complete, {self.global_steps} samples have been added")

    async def _processor_worker(self):
        """
        Streaming worker coroutines, a sample is submitted for processing without waiting for batches
        """
        while True:
            if self.paused or await self._should_pause_generation():
                print(
                    "[FullyAsyncRollouter][Processor] Received pause signal, waiting for remaining tasks to return..."
                )
                async with self.lock:
                    self.paused = True
                    self._resume_event.clear()

                resume_future = asyncio.ensure_future(self._resume_event.wait())
                try:
                    # Drain: wait for either (a) at least one active task to finish, or
                    # (b) a resume signal (reset_staleness / monitor flipping paused=False) to
                    # break the drain early so new samples can be submitted to free replicas.
                    # We do NOT hold the lock during the wait, so publishers can acquire it to
                    # update paused / staleness_samples concurrently.
                    while self.active_tasks and not resume_future.done():
                        wait_set = set(self.active_tasks) | {resume_future}
                        done, _pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                        actual_done = done - {resume_future}
                        if actual_done:
                            async with self.lock:
                                for task in actual_done:
                                    self.active_tasks.discard(task)
                            for task in actual_done:
                                await task
                        if resume_future in done:
                            print(
                                "[FullyAsyncRollouter][Processor] "
                                "Drain interrupted by resume signal, resuming generation early "
                                f"(active tasks remaining: {len(self.active_tasks)})"
                            )
                            break

                    # block until resuming
                    if not resume_future.done():
                        self.idle_start_time = time.time()
                        await resume_future
                finally:
                    if not resume_future.done():
                        resume_future.cancel()
                        await asyncio.gather(resume_future, return_exceptions=True)
                continue
            # Get sample from appropriate queue and immediately mark task as done
            rollout_sample = await self.pending_queue.get()
            self.pending_queue.task_done()

            if rollout_sample is None:
                print(
                    "[FullyAsyncRollouter][Processor] Received end signal, waiting for remaining tasks to complete..."
                )
                while self.active_tasks:
                    await self._wait_for_one_active_task()
                break

            # Check whether the number of concurrent tasks exceeds the limit
            while len(self.active_tasks) >= self._active_task_limit():
                await self._wait_for_one_active_task()

            if self._hpt_trajectory_scheduler_enabled():
                await self._submit_hpt_trajectory_attempts(rollout_sample)
                continue

            # Submit single sample processing
            if self.paused:
                await self._resume_event.wait()
            async with self.lock:
                task = safe_create_task(
                    self._process_single_sample_streaming(rollout_sample),
                    name=rollout_sample.sample_id,
                    task_set=self.active_tasks,
                )

    async def _wait_for_one_active_task(self):
        if not self.active_tasks:
            return
        done_tasks, _pending_tasks = await asyncio.wait(set(self.active_tasks), return_when=asyncio.FIRST_COMPLETED)
        async with self.lock:
            for task in done_tasks:
                self.active_tasks.discard(task)
        for task in done_tasks:
            await task

    def _hpt_trajectory_scheduler_enabled(self) -> bool:
        config = getattr(self, "config", None)
        if config is None:
            return False
        return bool(
            getattr(self, "hpt_rollout_gate", None) is not None
            and OmegaConf.select(config, "async_hpt.trajectory_scheduler.enabled", default=False)
        )

    def _active_task_limit(self) -> int:
        if self._hpt_trajectory_scheduler_enabled():
            return int(self.max_concurrent_trajectory_attempts)
        return int(self.max_concurrent_samples)

    async def _submit_hpt_trajectory_attempts(self, rollout_sample: RolloutSample) -> None:
        source_batch = rollout_sample.full_batch
        rollout_n = int(self.config.actor_rollout_ref.rollout.n)
        if len(source_batch) != rollout_n:
            raise ValueError(
                "HPT trajectory scheduler expects one RolloutSample to contain exactly rollout.n rows; "
                f"sample_id={rollout_sample.sample_id!r} len={len(source_batch)} rollout_n={rollout_n}"
            )

        prompt_uid = extract_prompt_uid_from_generation_batch(source_batch)
        group_uid = f"uid_{rollout_sample.sample_id}"
        async with self.lock:
            if group_uid in self.hpt_scheduler_groups:
                raise ValueError(f"Duplicate HPT scheduler group_uid={group_uid!r}")
            self.hpt_scheduler_groups[group_uid] = {
                "rollout_sample": rollout_sample,
                "source_batch": source_batch,
                "prompt_uid": prompt_uid,
            }

        for rollout_index in range(rollout_n):
            while len(self.active_tasks) >= self._active_task_limit():
                await self._wait_for_one_active_task()

            if self.paused:
                await self._resume_event.wait()

            attempt_batch = source_batch[[rollout_index]]
            attempt_batch.non_tensor_batch["hpt_rollout_index"] = np.array([rollout_index], dtype=object)
            async with self.lock:
                safe_create_task(
                    self._process_hpt_trajectory_attempt_streaming(
                        rollout_sample=rollout_sample,
                        group_uid=group_uid,
                        prompt_uid=prompt_uid,
                        rollout_index=rollout_index,
                        attempt_batch=attempt_batch,
                    ),
                    name=f"{rollout_sample.sample_id}/attempt_{rollout_index}",
                    task_set=self.active_tasks,
                )

    async def _process_hpt_trajectory_attempt_streaming(
        self,
        *,
        rollout_sample: RolloutSample,
        group_uid: str,
        prompt_uid: str,
        rollout_index: int,
        attempt_batch,
    ) -> None:
        del rollout_sample
        try:
            ret = await self.async_rollout_manager.generate_sequences_single(attempt_batch)
        except Exception as exc:
            timeout_exc = _unwrap_read_timeout_failure(exc)
            if timeout_exc is not None:
                result = HptTrajectoryAttemptResult(
                    group_uid=group_uid,
                    prompt_uid=prompt_uid,
                    rollout_index=rollout_index,
                    payload=None,
                    failed=True,
                    failure_reason="read_timeout",
                )
                await self._record_hpt_trajectory_attempt_result(result)
                return
            web_osgym_context = _unwrap_web_osgym_infra_failure(exc)
            if web_osgym_context is not None:
                result = HptTrajectoryAttemptResult(
                    group_uid=group_uid,
                    prompt_uid=prompt_uid,
                    rollout_index=rollout_index,
                    payload=None,
                    failed=True,
                    failure_reason="web_osgym_infra_failure",
                )
                await self._record_hpt_trajectory_attempt_result(result)
                return
            raise

        if _has_infra_abort_marker(ret):
            result = HptTrajectoryAttemptResult(
                group_uid=group_uid,
                prompt_uid=prompt_uid,
                rollout_index=rollout_index,
                payload=None,
                failed=True,
                failure_reason="infra_abort",
            )
        else:
            result = HptTrajectoryAttemptResult(
                group_uid=group_uid,
                prompt_uid=prompt_uid,
                rollout_index=rollout_index,
                payload=ret,
            )
        await self._record_hpt_trajectory_attempt_result(result)

    async def _record_hpt_trajectory_attempt_result(self, result: HptTrajectoryAttemptResult) -> None:
        ready_groups = []
        failed_groups = []
        states: dict[str, dict[str, Any]] = {}
        async with self.lock:
            if result.group_uid in self.hpt_closed_group_uids:
                return

            self.hpt_rollout_accumulator.add(result)
            failed_groups = self.hpt_rollout_accumulator.pop_failed()
            ready_groups = self.hpt_rollout_accumulator.pop_ready()

            for group in [*failed_groups, *ready_groups]:
                self.hpt_closed_group_uids.add(group.group_uid)
                state = self.hpt_scheduler_groups.pop(group.group_uid, None)
                if state is not None:
                    states[group.group_uid] = state

        for failed_group in failed_groups:
            state = states.get(failed_group.group_uid)
            if state is not None:
                self._drop_failed_hpt_scheduler_group(failed_group, state)

        for completed_group in ready_groups:
            state = states.get(completed_group.group_uid)
            if state is not None:
                await self._queue_completed_rollout_sample(
                    state["rollout_sample"],
                    source_batch=state["source_batch"],
                    generated_batch=completed_group.payload,
                    group_uid=completed_group.group_uid,
                )

    def _drop_failed_hpt_scheduler_group(
        self,
        failed_group: FailedHptPromptGroup,
        state: dict[str, Any],
    ) -> None:
        rollout_sample = state["rollout_sample"]
        if failed_group.failure_reason in {"read_timeout", "web_osgym_infra_failure"}:
            self.timeout_dropped_samples += 1
        self.processed_sample_count += 1
        log_context = _extract_rollout_sample_log_context(rollout_sample)
        log_context.update(
            {
                "prompt_uid": failed_group.prompt_uid,
                "group_uid": failed_group.group_uid,
                "failure_reason": failed_group.failure_reason,
                "completed_attempts": failed_group.completed_attempts,
            }
        )
        context_suffix = " ".join(f"{key}={value!r}" for key, value in log_context.items() if value is not None)
        if context_suffix:
            context_suffix = f" {context_suffix}"
        print(
            "[FullyAsyncRollouter] Dropped HPT trajectory-scheduler group "
            f"sample_id={rollout_sample.sample_id!r}{context_suffix} before HPT gate and queue put"
        )

    async def _reserve_completed_sample_slot(self) -> bool:
        async with self.lock:
            if self.completed_samples >= self.max_completed_samples:
                return False
            self.completed_samples += 1
            self.staleness_samples = self.completed_samples
            return True

    async def _queue_completed_rollout_sample(
        self,
        rollout_sample: RolloutSample,
        *,
        source_batch,
        generated_batch,
        group_uid: str,
    ) -> None:
        if not await self._reserve_completed_sample_slot():
            self.dropped_stale_samples += 1
            self.processed_sample_count += 1
            log_context = _extract_rollout_sample_log_context(rollout_sample)
            context_suffix = " ".join(f"{key}={value!r}" for key, value in log_context.items() if value is not None)
            if context_suffix:
                context_suffix = f" {context_suffix}"
            print(
                "[FullyAsyncRollouter] Dropped over-budget completed sample group "
                f"sample_id={rollout_sample.sample_id!r}{context_suffix} before HPT gate and queue put"
            )
            return
        if self.hpt_rollout_gate is not None:
            self.hpt_rollout_gate.route_rollout_sample(
                rollout_sample,
                source_batch=source_batch,
                generated_batch=generated_batch,
                group_uid=group_uid,
            )
        else:
            rollout_sample.full_batch = generated_batch
            assign_training_group_uid(rollout_sample.full_batch, group_uid)
        rollout_sample.rollout_status = await self.get_statistics()

        success = await self.message_queue_client.put_sample(
            sample=ray.cloudpickle.dumps(rollout_sample),
        )
        if success:
            self.total_generated_samples += 1
        else:
            self.dropped_stale_samples += 1
        self.processed_sample_count += 1

    async def _process_single_sample_streaming(self, rollout_sample: RolloutSample):
        """Process a single sample streamingly"""
        # Calling asynchronous generation methods
        source_batch = rollout_sample.full_batch
        try:
            ret = await self.async_rollout_manager.generate_sequences_single(source_batch)
        except Exception as exc:
            timeout_exc = _unwrap_read_timeout_failure(exc)
            if timeout_exc is not None:
                self.timeout_dropped_samples += 1
                self.processed_sample_count += 1
                log_context = _extract_rollout_sample_log_context(rollout_sample)
                context_suffix = " ".join(f"{key}={value!r}" for key, value in log_context.items() if value is not None)
                if context_suffix:
                    context_suffix = f" {context_suffix}"
                print(
                    "[FullyAsyncRollouter] Dropped timeout sample group "
                    f"sample_id={rollout_sample.sample_id!r}{context_suffix} before queue put"
                )
                return
            web_osgym_context = _unwrap_web_osgym_infra_failure(exc)
            if web_osgym_context is not None:
                self.timeout_dropped_samples += 1
                self.processed_sample_count += 1
                log_context = _extract_rollout_sample_log_context(rollout_sample)
                log_context.update(web_osgym_context)
                context_suffix = " ".join(f"{key}={value!r}" for key, value in log_context.items() if value is not None)
                if context_suffix:
                    context_suffix = f" {context_suffix}"
                print(
                    "[FullyAsyncRollouter] Dropped Web/OSGym infra-failed sample group "
                    f"sample_id={rollout_sample.sample_id!r}{context_suffix} before queue put"
                )
                return
            raise
        if self.hpt_rollout_gate is not None and _has_infra_abort_marker(ret):
            self.processed_sample_count += 1
            log_context = _extract_rollout_sample_log_context(rollout_sample)
            log_context.update(_extract_infra_abort_log_context(ret))
            context_suffix = " ".join(f"{key}={value!r}" for key, value in log_context.items() if value is not None)
            if context_suffix:
                context_suffix = f" {context_suffix}"
            print(
                "[FullyAsyncRollouter] Dropped infra-aborted sample group "
                f"sample_id={rollout_sample.sample_id!r}{context_suffix} before HPT gate and queue put"
            )
            return
        group_uid = f"uid_{rollout_sample.sample_id}"
        await self._queue_completed_rollout_sample(
            rollout_sample,
            source_batch=source_batch,
            generated_batch=ret,
            group_uid=group_uid,
        )

    async def _streaming_generation_main(self):
        """The main entry method for stream processing"""

        if self.async_rollout_manager is None:
            await self._init_async_rollout_manager()

        # Start the streaming loop
        print(f"[FullyAsyncRollouter] Start streaming mode, maximum concurrent samples: {self.max_concurrent_samples}")

        # Start sample feed coroutine, streaming process coroutine
        self.feed_task = safe_create_task(self._feed_samples(), name="feed_task")
        self.processor_task = safe_create_task(self._processor_worker(), name="processor_task")

        try:
            # Wait for sample feed to complete
            # Use asyncio.wait to monitor all tasks. If processor exits early,
            # detect it instead of blocking on feed_task (it might be stuck on a full queue).
            done, pending = await asyncio.wait(
                [self.feed_task, self.processor_task], return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                if task.exception():
                    raise task.exception()

            if self.feed_task not in done:
                raise RuntimeError("Processor task exited prematurely")

            print("[FullyAsyncRollouter] Sample feed completed")

            # Wait for streaming to complete
            await self.processor_task
            print("[FullyAsyncRollouter] Streaming process completed")

            await self.pending_queue.join()
            print("[FullyAsyncRollouter] pending_queue joined")

        except Exception as e:
            print(f"[FullyAsyncRollouter] Streaming process exception: {e}")
            raise e

        finally:
            if self.feed_task and not self.feed_task.done():
                self.feed_task.cancel()
                await asyncio.gather(self.feed_task, return_exceptions=True)

            if self.processor_task and not self.processor_task.done():
                self.processor_task.cancel()
                await asyncio.gather(self.processor_task, return_exceptions=True)

            self.feed_task = None
            self.processor_task = None

            # Send a finish signal
            await self.message_queue_client.put_sample(sample=None)

            async with self.lock:
                self.running = False

    async def fit(self):
        """
        Start the async rollouter - entry point that sets up and runs async tasks
        Main async fit method that coordinates all coroutines
        """

        print("[FullyAsyncRollouter] Starting FullyAsyncRollouter...")

        if self.message_queue_client is None:
            raise ValueError("MessageQueue client not set. Call set_message_queue_client() first.")

        # Set the running status flag
        async with self.lock:
            self.paused = False
            self.running = True
            self._resume_event.set()

        # Create the main asynchronous task
        generation_task = safe_create_task(self._streaming_generation_main(), name="generation_task")
        monitor_task = safe_create_task(self._async_monitor_loop(), name="monitor_task")

        try:
            # Run build and monitoring tasks concurrently
            results = await asyncio.gather(generation_task, monitor_task, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                    raise result
        except Exception as e:
            print(f"[FullyAsyncRollouter] Asynchronous task execution error: {e}")
            raise
        finally:
            if not generation_task.done():
                generation_task.cancel()
            if not monitor_task.done():
                monitor_task.cancel()

            # Wait for the task to complete
            await asyncio.gather(generation_task, monitor_task, return_exceptions=True)

        print("[FullyAsyncRollouter] Rollouter fit completed")

    async def _async_monitor_loop(self):
        """
        Async coroutine for monitoring:
        Function 1: Log information output
        Function 2: Trigger rollout recovery
        """
        last_stats_time = time.time()
        stats_interval = 60.0
        check_interval = 10.0

        while True:
            async with self.lock:
                if not self.running:
                    break
            await asyncio.sleep(check_interval)
            # Print statistics periodically
            current_time = time.time()
            if current_time - last_stats_time >= stats_interval:
                stats = await self.get_statistics()
                print(f"[FullyAsyncRollouter][MonitorLoop][Statistics] {pformat(stats)}")
                last_stats_time = current_time

            # Trigger rollout recovery
            if self.paused and not await self._should_pause_generation():
                async with self.lock:
                    self.paused = False
                    print("[FullyAsyncRollouter][ShouldPause] resume rollouter.")
                    self._resume_event.set()

    async def _should_pause_generation(self) -> bool:
        """Determine whether the build should be paused"""
        queue_stats = await self.message_queue_client.get_statistics()
        queue_size = queue_stats["queue_size"]

        if queue_size >= self.max_queue_size:
            if not self.paused:
                print(
                    f"[FullyAsyncRollouter][ShouldPause]  "
                    f"due to full queue: size={queue_size}, max={self.max_queue_size}"
                )
            return True

        if self.completed_samples >= self.max_completed_samples:
            if not self.paused:
                print(
                    "[FullyAsyncRollouter][ShouldPause] "
                    f"due to "
                    f"completed_samples {self.completed_samples} >= max_completed_samples {self.max_completed_samples} "
                )
            return True

        if self._hpt_trajectory_scheduler_enabled():
            completed_attempt_storage = self.hpt_rollout_accumulator.completed_attempt_storage_count(
                queue_size=queue_size
            )
            max_completed_attempt_storage = self.max_completed_samples * int(
                self.config.actor_rollout_ref.rollout.n
            )
            if completed_attempt_storage >= max_completed_attempt_storage:
                if not self.paused:
                    print(
                        "[FullyAsyncRollouter][ShouldPause] "
                        "due to HPT completed attempt storage "
                        f"{completed_attempt_storage} >= {max_completed_attempt_storage}"
                    )
                return True

        return False

    async def get_statistics(self) -> dict:
        queue_stats = await self.message_queue_client.get_statistics()
        max_concurrent_trajectories = getattr(self, "max_concurrent_trajectory_attempts", None)
        if max_concurrent_trajectories is None:
            rollout_n = int(OmegaConf.select(self.config, "actor_rollout_ref.rollout.n", default=1))
            max_concurrent_trajectories = int(self.max_concurrent_samples) * rollout_n

        stats = {
            # monitor stats
            "monitor/active_tasks_size": len(self.active_tasks),
            "monitor/queue/pending_queue_size": self.pending_queue.qsize(),
            "monitor/queue/mq_queue_size": queue_stats["queue_size"],
            "monitor/hpt/open_prompt_groups": (
                self.hpt_rollout_accumulator.open_group_count()
                if self._hpt_trajectory_scheduler_enabled()
                else 0
            ),
            "monitor/hpt/stranded_completed_attempts": (
                self.hpt_rollout_accumulator.stranded_count()
                if self._hpt_trajectory_scheduler_enabled()
                else 0
            ),
            "monitor/hpt/completed_attempt_storage": (
                self.hpt_rollout_accumulator.completed_attempt_storage_count(queue_size=queue_stats["queue_size"])
                if self._hpt_trajectory_scheduler_enabled()
                else 0
            ),
            # counting stats
            "count/total_generated_samples": self.total_generated_samples,
            "count/completed_samples": self.completed_samples,
            "count/staleness_samples": self.staleness_samples,
            "count/dropped_stale_samples": self.dropped_stale_samples,
            "count/timeout_dropped_samples": self.timeout_dropped_samples,
            # static stats
            "static/max_required_samples": self.max_required_samples,
            "static/max_completed_samples": self.max_completed_samples,
            "static/required_samples": self.required_samples,
            "static/staleness_threshold": self.staleness_threshold,
            "static/max_queue_size": self.max_queue_size,
            "static/max_concurrent_samples": self.max_concurrent_samples,
            "static/max_concurrent_trajectories": max_concurrent_trajectories,
        }
        if self.hpt_rollout_gate is not None:
            stats.update(self.hpt_rollout_gate.statistics())

        return stats
