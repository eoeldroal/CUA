# Copyright 2023-2024 SGLang Team
# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
import dataclasses
import json
import logging
import os
import time
import zlib
from typing import Any, Optional

import ray
import sglang
import sglang.srt.entrypoints.engine
import torch
from packaging import version
from ray.actor import ActorHandle
from sglang.srt.entrypoints.http_server import (
    ServerArgs,
    _GlobalState,
    app,
    set_global_state,
)
from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    GenerateReqInput,
    PauseGenerationReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
)
from sglang.srt.managers.tokenizer_manager import ServerStatus

from verl.experimental.agent_loop.teacher_prompt import TeacherLogprobRequestMetadata
from verl.protocol import DataProto
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_visible_devices_keyword
from verl.utils.net_utils import is_valid_ipv6_address
from verl.utils.profiler import DistProfiler, build_sglang_profiler_args
from verl.utils.rollout_phase_trace import should_enable_qwenvl_processor_debug, trace_rollout_phase
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.replica import RolloutMode, RolloutReplica, TokenOutput
from verl.workers.rollout.sglang_rollout.sglang_rollout import _set_envs_and_config
from verl.workers.rollout.sglang_rollout.utils import SGLANG_LORA_NAME
from verl.workers.rollout.utils import (
    build_sglang_prompt_token_contract,
    get_max_position_embeddings,
    run_uvicorn,
)

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)

_ASYNC_SKD_TRACE = int(os.getenv("VERL_ASYNC_SKD_TRACE", os.getenv("VERL_SKD_DEBUG", "0")))
_ASYNC_SKD_CHUNK_TRACE = int(os.getenv("VERL_ASYNC_SKD_CHUNK_TRACE", "0"))


def _trace_async_skd(stage: str, **fields: Any) -> None:
    if _ASYNC_SKD_TRACE <= 0:
        return
    fields = {"pid": os.getpid(), "mono_ns": time.monotonic_ns(), **fields}
    parts = [f"{key}={value!r}" for key, value in fields.items()]
    suffix = f" {' '.join(parts)}" if parts else ""
    print(f"[ASYNC_SKD_TRACE] stage={stage}{suffix}", flush=True)


def _apply_rollout_trace_sglang_debug(args: dict[str, Any]) -> bool:
    if not should_enable_qwenvl_processor_debug():
        return False
    args["log_level"] = "debug"
    return True


def _safe_len(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(value)
    except TypeError:
        return 1


def _count_compact_prompt_logprob_rows(meta_info: dict, num_prompt_logprobs: int) -> int:
    if num_prompt_logprobs > 0:
        return sum(1 for row in meta_info.get("input_top_logprobs") or [] if row is not None)

    count = 0
    for row in meta_info.get("input_token_logprobs") or []:
        if row is None:
            continue
        logprob, _, _ = row
        if logprob is not None:
            count += 1
    return count


def _token_edges(ids: Any, *, head: int = 8, tail: int = 8) -> dict[str, list[int]]:
    values = [int(token_id) for token_id in list(ids)]
    if len(values) <= head + tail:
        return {"all": values}
    return {"head": values[:head], "tail": values[-tail:]}


def _token_window(ids: Any, start: int, *, radius: int = 2) -> dict[str, Any]:
    values = [int(token_id) for token_id in list(ids)]
    left = max(0, int(start) - radius)
    right = min(len(values), int(start) + radius + 3)
    return {
        "start": int(start),
        "left": left,
        "right": right,
        "tokens": values[left:right],
    }


def _count_none_prompt_logprob_rows(meta_info: dict, num_prompt_logprobs: int) -> int:
    if num_prompt_logprobs > 0:
        return sum(1 for row in meta_info.get("input_top_logprobs") or [] if row is None)
    count = 0
    for row in meta_info.get("input_token_logprobs") or []:
        if row is None:
            count += 1
            continue
        logprob, _, _ = row
        if logprob is None:
            count += 1
    return count


visible_devices_keyword = get_visible_devices_keyword()


def _extract_prompt_logprobs_sglang(
    meta_info: dict,
    num_prompt_logprobs: int,
    sequence_length: int,
    result_dict: dict[str, list],
) -> None:
    """Shape SGLang input-logprobs into the vLLM ``extract_prompt_logprobs`` contract.

    Populates ``result_dict`` with two ``[sequence_length, max(num_prompt_logprobs, 1)]``
    lists — ``prompt_ids`` and ``prompt_logprobs`` — so the distillation teacher
    consumer can treat vLLM and SGLang teachers interchangeably.
    SGLang returns input logprobs with length ``S == len(input_ids)`` whose first
    entry has ``logprob=None`` (no predicting context). That matches the vLLM
    convention, so we skip entry 0 and append a trailing dummy row to keep the
    total length equal to the consumer's ``len(sequence_ids)`` assertion.
    """
    input_token_logprobs = meta_info.get("input_token_logprobs") or []
    if num_prompt_logprobs > 0:
        input_top_logprobs = meta_info.get("input_top_logprobs") or []
    prompt_ids_ls: list[list[int]] = []
    prompt_logprobs_ls: list[list[float]] = []
    # Entry 0 has logprob=None (no predicting context); skip it, matching vLLM.
    for position in range(1, len(input_token_logprobs)):
        if num_prompt_logprobs == 0:
            logprob, token_id, _ = input_token_logprobs[position]
            prompt_ids_ls.append([int(token_id)])
            prompt_logprobs_ls.append([float(logprob)])
        else:
            top_entries = input_top_logprobs[position]
            # SGLang returns ranked best-first; we preserve that ordering so rank
            # 0 is the top-1 token, matching the vLLM extractor's rank-1 slot.
            ids = [int(tok_id) for _, tok_id, _ in top_entries]
            logprobs = [float(logprob) for logprob, _, _ in top_entries]
            assert len(ids) == num_prompt_logprobs, (
                f"SGLang returned {len(ids)} top logprobs at position {position}, expected {num_prompt_logprobs}."
            )
            prompt_ids_ls.append(ids)
            prompt_logprobs_ls.append(logprobs)
    # Trailing dummy row so total length == len(sequence_ids), matching vLLM.
    pad_width = max(num_prompt_logprobs, 1)
    prompt_ids_ls.append([0] * pad_width)
    prompt_logprobs_ls.append([0.0] * pad_width)
    assert len(prompt_ids_ls) == sequence_length, (
        f"SGLang prompt_logprobs length ({len(prompt_ids_ls)}) does not match "
        f"sequence length ({sequence_length}); check logprob_start_len=0 invariant."
    )
    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls


def _extract_skd_delta_prompt_logprobs_sglang(
    meta_info: dict,
    num_prompt_logprobs: int,
    sequence_length: int,
    result_dict: dict[str, list],
    prompt_logprobs_start_len: int,
    expected_mm_prefix_surplus: Optional[int] = None,
    expected_logprob_rows: Optional[int] = None,
) -> None:
    """Extract SKD suffix rows from SGLang compact prompt-logprob delta output."""
    if prompt_logprobs_start_len <= 0:
        raise ValueError(f"SKD delta prompt_logprobs requires positive start len, got {prompt_logprobs_start_len}.")

    input_token_logprobs = meta_info.get("input_token_logprobs") or []
    if num_prompt_logprobs > 0:
        input_top_logprobs = meta_info.get("input_top_logprobs") or []
    prompt_tokens = meta_info.get("prompt_tokens")
    prompt_ids_ls: list[list[int]] = []
    prompt_logprobs_ls: list[list[float]] = []

    if expected_logprob_rows is not None:
        expected_len = int(expected_logprob_rows)
    else:
        expected_len = sequence_length - prompt_logprobs_start_len - 1
    if expected_len < 0:
        raise ValueError(
            f"Invalid SGLang SKD delta prompt_logprobs range: sequence_length={sequence_length}, "
            f"prompt_logprobs_start_len={prompt_logprobs_start_len}."
        )
    expected_total_rows = expected_len + 1
    # NOTE:
    # `meta_info["prompt_tokens"]` is not stable enough to use as a hard contract
    # boundary here. Depending on the request path and backend internals, it may be
    # reported in either expanded or compact coordinates. Our authoritative
    # contract is instead:
    #   1) request-side `expected_logprob_rows`
    #   2) returned row count
    #   3) leading placeholder semantics for delta mode
    #
    # We therefore keep `prompt_tokens` only for tracing/debugging and do not fail
    # the request based on it.

    # SGLang regular requests align input logprob arrays to
    # origin_input_ids[logprob_start_len:]:
    # - row 0 is an explicit None/no-context placeholder
    # - the final sampling-token row is removed
    # Therefore an exact SKD request must return:
    #   row 0   -> placeholder for the guard prefix token at start_len
    #   row 1.. -> exact chunk rows
    if num_prompt_logprobs == 0:
        raw_rows = list(input_token_logprobs)
        if not raw_rows:
            raise ValueError("SGLang SKD delta input_token_logprobs returned no rows.")
        if len(raw_rows) != expected_total_rows:
            raise ValueError(
                "SGLang SKD delta input_token_logprobs violated the exact-position contract: "
                f"returned={len(raw_rows)}, expected_total_rows={expected_total_rows}, "
                f"expected_logprob_rows={expected_len}, prompt_logprobs_start_len={prompt_logprobs_start_len}."
            )
        if raw_rows[0] is None or raw_rows[0][0] is not None:
            raise ValueError(
                "SGLang SKD delta input_token_logprobs expected a leading None placeholder row "
                f"at prompt_logprobs_start_len={prompt_logprobs_start_len}, got {raw_rows[0]!r}."
            )
        if any(entry is None or entry[0] is None for entry in raw_rows[1:]):
            raise ValueError("SGLang SKD delta input_token_logprobs had unexpected placeholder rows after index 0.")
        selected_rows = raw_rows[1:]
        for logprob, token_id, _ in selected_rows:
            prompt_ids_ls.append([int(token_id)])
            prompt_logprobs_ls.append([float(logprob)])
    else:
        raw_rows = list(input_top_logprobs)
        if not raw_rows:
            raise ValueError("SGLang SKD delta input_top_logprobs returned no rows.")
        if len(raw_rows) != expected_total_rows:
            raise ValueError(
                "SGLang SKD delta input_top_logprobs violated the exact-position contract: "
                f"returned={len(raw_rows)}, expected_total_rows={expected_total_rows}, "
                f"expected_logprob_rows={expected_len}, prompt_logprobs_start_len={prompt_logprobs_start_len}."
            )
        if raw_rows[0] is not None:
            raise ValueError(
                "SGLang SKD delta input_top_logprobs expected a leading None placeholder row "
                f"at prompt_logprobs_start_len={prompt_logprobs_start_len}, got {raw_rows[0]!r}."
            )
        if any(top_entries is None for top_entries in raw_rows[1:]):
            raise ValueError("SGLang SKD delta input_top_logprobs had unexpected placeholder rows after index 0.")
        selected_rows = raw_rows[1:]
        for top_entries in selected_rows:
            ids = [int(tok_id) for _, tok_id, _ in top_entries]
            logprobs = [float(logprob) for logprob, _, _ in top_entries]
            assert len(ids) == num_prompt_logprobs, (
                f"SGLang returned {len(ids)} top logprobs in SKD delta mode, expected {num_prompt_logprobs}."
            )
            prompt_ids_ls.append(ids)
            prompt_logprobs_ls.append(logprobs)

    returned_len = len(prompt_ids_ls)
    if returned_len < expected_len:
        raise ValueError(
            f"SGLang SKD delta prompt_logprobs length ({returned_len}) is shorter than expected suffix "
            f"length ({expected_len}) for sequence_length={sequence_length}, "
            f"prompt_logprobs_start_len={prompt_logprobs_start_len}, "
            f"expected_logprob_rows={expected_logprob_rows}. "
            "This cannot be repaired by multimodal prefix trimming."
        )

    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls


def _resolve_teacher_request_contract(
    request_contract_proto: Optional[DataProto],
    *,
    prompt_ids: list[int],
    prompt_logprobs_start_len: Optional[int],
    prompt_logprobs_expected_len: Optional[int],
    expected_mm_prefix_surplus: Optional[int],
) -> tuple[
    Optional[TeacherLogprobRequestMetadata],
    Optional[int],
    Optional[int],
    Optional[int],
]:
    if request_contract_proto is None:
        return None, prompt_logprobs_start_len, prompt_logprobs_expected_len, expected_mm_prefix_surplus

    contract = TeacherLogprobRequestMetadata.from_dataproto(request_contract_proto)
    normalized_prompt_len = len(list(prompt_ids))
    if contract.sequence_length is not None and contract.sequence_length != normalized_prompt_len:
        raise ValueError(
            "Teacher logprob request contract sequence length diverged from the server prompt_ids: "
            f"contract_seq_len={contract.sequence_length}, server_seq_len={normalized_prompt_len}."
        )
    if prompt_logprobs_start_len is not None and int(prompt_logprobs_start_len) != contract.logprob_start_len:
        raise ValueError(
            "Teacher logprob request contract start len diverged from sampling params: "
            f"contract_start={contract.logprob_start_len}, sampled_start={prompt_logprobs_start_len}."
        )
    if (
        prompt_logprobs_expected_len is not None
        and int(prompt_logprobs_expected_len) != contract.expected_logprob_rows
    ):
        raise ValueError(
            "Teacher logprob request contract expected rows diverged from sampling params: "
            f"contract_rows={contract.expected_logprob_rows}, sampled_rows={prompt_logprobs_expected_len}."
        )
    if (
        expected_mm_prefix_surplus is not None
        and int(expected_mm_prefix_surplus) != contract.expected_mm_prefix_surplus
    ):
        raise ValueError(
            "Teacher logprob request contract multimodal surplus diverged from sampling params: "
            f"contract_surplus={contract.expected_mm_prefix_surplus}, sampled_surplus={expected_mm_prefix_surplus}."
        )
    return (
        contract,
        contract.logprob_start_len,
        contract.expected_logprob_rows,
        contract.expected_mm_prefix_surplus,
    )


class SGLangHttpServer:
    """SGLang http server in single node, this is equivalent to launch server with command line:
    ```
    python -m sglang.launch_server --node-rank 0 --nnode 1 ...
    ```

    Args:
        config (DictConfig): full config.
        rollout_mode (RolloutMode): rollout mode.
        replica_rank (int): replica rank, a replica may contain multiple nodes.
        node_rank (int): node rank.
        nnodes (int): number of nodes.
        cuda_visible_devices (str): cuda visible devices.
    """

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        rollout_mode: RolloutMode,
        workers: list[ActorHandle],
        replica_rank: int,
        node_rank: int,
        nnodes: int,
        cuda_visible_devices: str,
        base_gpu_id: int,
    ):
        print(f"SGLang http server: {rollout_mode=}, {replica_rank=}, {node_rank=}, {nnodes=}, {cuda_visible_devices=}")
        os.environ[visible_devices_keyword] = cuda_visible_devices

        self.config: RolloutConfig = omega_conf_to_dataclass(config)
        self.model_config: HFModelConfig = omega_conf_to_dataclass(model_config, dataclass_type=HFModelConfig)
        max_position_embeddings = get_max_position_embeddings(self.model_config.hf_config)
        if self.config.max_model_len is None:
            self.config.max_model_len = max_position_embeddings
        else:
            if self.config.max_model_len > max_position_embeddings:
                raise ValueError(
                    f"max_model_len ({self.config.max_model_len}) should be less than or equal to "
                    f"max_position_embeddings ({max_position_embeddings})"
                )
        self.rollout_mode = rollout_mode
        self.workers = workers

        self.replica_rank = replica_rank
        self.node_rank = node_rank
        self.nnodes = nnodes
        self.base_gpu_id = base_gpu_id
        # model weights version, set by ServerAdapter when update weights.
        self.global_steps = None

        if self.rollout_mode != RolloutMode.HYBRID and self.config.load_format == "dummy":
            logger.warning(f"rollout mode is {self.rollout_mode}, load_format is dummy, set to auto")
            self.config.load_format = "auto"

        # used for http server
        self._server_address = ray.util.get_node_ip_address().strip("[]")
        self._server_port = None

        # used for controlling sglang server profiler
        profiler_config = self.config.profiler
        tool_config = None
        if profiler_config is not None:
            if profiler_config.tool in ["torch", "npu"]:
                tool_config = omega_conf_to_dataclass((profiler_config.tool_config or {}).get(profiler_config.tool))
            else:
                logger.warning(f"agent loop only support torch and npu profiler, got {profiler_config.tool}")
                profiler_config = None
        self.profiler_controller = DistProfiler(self.replica_rank, config=profiler_config, tool_config=tool_config)

        self._master_address = None
        self._master_port = None
        self._master_sock = None
        if self.node_rank == 0:
            self._master_address = self._server_address
            dist_init_port_base = int(os.environ.get("VERL_SGLANG_DIST_INIT_PORT_BASE", "45000"))
            dist_init_port_stride = int(os.environ.get("VERL_SGLANG_DIST_INIT_PORT_STRIDE", "32"))
            group_seed = f"{self.rollout_mode.value}:{os.path.basename(self.model_config.local_path)}"
            group_offset = zlib.crc32(group_seed.encode("utf-8")) % 256
            self._master_port = dist_init_port_base + (group_offset + self.replica_rank) * dist_init_port_stride
            logger.info(
                f"SGLangHttpServer, replica_rank: {self.replica_rank}, "
                f"master address: {self._master_address}, port: {self._master_port}"
            )

    def get_master_address(self):
        """Get master address and port for init NCCL process group."""
        return self._master_address, self._master_port

    def get_server_address(self):
        """Get http server address and port."""
        assert self._server_port is not None, "http server is not launched, port is None"
        return self._server_address, self._server_port

    async def launch_server(self, master_address: str = None, master_port: int = None):
        if self.node_rank != 0:
            assert master_address and master_port, "non-master node should provide master address and port"
            self._master_address = master_address
            self._master_port = master_port

        engine_kwargs = self.config.get("engine_kwargs", {}).get("sglang", {}) or {}
        attention_backend = engine_kwargs.pop("attention_backend", None)
        quantization = self.config.get("quantization", None)
        if quantization is not None:
            if quantization == "fp8":
                assert version.parse(sglang.__version__) >= version.parse("0.5.5"), (
                    "sglang>=0.5.5 is required for FP8 quantization"
                )
                FP8_BLOCK_QUANT_KWARGS = {
                    "activation_scheme": "dynamic",
                    "fmt": "e4m3",
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                }
                fp8_block_quant_kwargs = dict(FP8_BLOCK_QUANT_KWARGS)
            else:
                raise ValueError(f"Currently only support fp8 quantization, got: {quantization}")
        infer_tp = self.config.tensor_model_parallel_size * self.config.data_parallel_size
        args = {
            "model_path": self.model_config.local_path,
            "dtype": self.config.dtype,
            "mem_fraction_static": self.config.gpu_memory_utilization,
            "disable_cuda_graph": self.config.enforce_eager,
            "enable_memory_saver": True,
            "base_gpu_id": self.base_gpu_id,
            "gpu_id_step": 1,
            "tp_size": infer_tp,
            "dp_size": self.config.data_parallel_size,
            "ep_size": self.config.expert_parallel_size,
            "node_rank": self.node_rank,
            "load_format": self.config.load_format,
            "nnodes": self.nnodes,
            "trust_remote_code": self.model_config.trust_remote_code,
            "max_running_requests": self.config.get("max_num_seqs", None),
            "log_level": "error",
            "mm_attention_backend": "fa3",
            "attention_backend": attention_backend if attention_backend is not None else "fa3",
            "skip_tokenizer_init": self.config.skip_tokenizer_init,
            "skip_server_warmup": True,
            "quantization": quantization,
            "json_model_override_args": json.dumps({"quantization_config": fp8_block_quant_kwargs})
            if quantization == "fp8"
            else json.dumps({}),
            **engine_kwargs,
        }
        qwenvl_debug_enabled = _apply_rollout_trace_sglang_debug(args)

        if args.get("nccl_port") is None:
            nccl_port_base = int(os.environ.get("VERL_SGLANG_NCCL_PORT_BASE", "41000"))
            nccl_port_stride = int(
                os.environ.get("VERL_SGLANG_NCCL_PORT_STRIDE", str(max(16, self.nnodes + 1)))
            )
            # Spread single-node SGLang TP rendezvous ports across rollout groups so
            # student hybrid servers and colocated teacher servers do not collide on
            # the same replica_rank-derived 410xx port.
            group_seed = f"{self.rollout_mode.value}:{os.path.basename(self.model_config.local_path)}"
            group_offset = zlib.crc32(group_seed.encode("utf-8")) % 256
            args["nccl_port"] = (
                nccl_port_base + (group_offset + self.replica_rank) * nccl_port_stride + self.node_rank
            )

        # update lora-related args
        if self.model_config.lora_rank > 0:
            args.update(
                {
                    "enable_lora": True,
                    "max_lora_rank": self.model_config.lora_rank,
                    "lora_target_modules": self.model_config.target_modules,
                }
            )
        dist_init_addr = (
            f"[{self._master_address}]:{self._master_port}"
            if is_valid_ipv6_address(self._master_address)
            else f"{self._master_address}:{self._master_port}"
        )
        args["dist_init_addr"] = dist_init_addr

        if self.config.prometheus.enable:
            if self.config.prometheus.served_model_name:
                # Extract model name from path if it's a full path
                served_model_name = self.config.prometheus.served_model_name
                if "/" in served_model_name:
                    # If it's a full path, extract the last part as model name
                    served_model_name = served_model_name.split("/")[-1]
                args["served_model_name"] = served_model_name

            # start sglang metrics
            args["enable_metrics"] = True

        # enable_weights_cpu_backup is supported in sglang>=0.5.3
        if "enable_weights_cpu_backup" in [f.name for f in dataclasses.fields(ServerArgs)]:
            enable_weights_cpu_backup = (
                True if self.rollout_mode == RolloutMode.COLOCATED or self.model_config.lora_rank > 0 else False
            )
            args["enable_weights_cpu_backup"] = enable_weights_cpu_backup

        if self.config.enable_rollout_routing_replay:
            args.update({"enable_return_routed_experts": True})

        # mtp
        if self.config.mtp.enable and self.config.mtp.enable_rollout:
            # Enable weights CPU backup for sglang >= 0.5.6
            if sglang.__version__ < "0.5.6":
                raise ValueError(f"sglang version {sglang.__version__} is not supported for MTP rollout")

            args["speculative_algorithm"] = self.config.mtp.speculative_algorithm
            args["speculative_num_steps"] = self.config.mtp.speculative_num_steps
            args["speculative_eagle_topk"] = self.config.mtp.speculative_eagle_topk
            args["speculative_num_draft_tokens"] = self.config.mtp.speculative_num_draft_tokens

            args["enable_weights_cpu_backup"] = True
            args["enable_draft_weights_cpu_backup"] = True

        # NOTE: We can't directly call SGLang's launch_server since it's not an async function.
        # https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py
        sglang.srt.entrypoints.engine._set_envs_and_config = _set_envs_and_config
        os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
        server_args = ServerArgs(**args)
        _trace_async_skd(
            "sglang.launch_server_args",
            replica_rank=self.replica_rank,
            node_rank=self.node_rank,
            requested_grammar_backend=args.get("grammar_backend"),
            server_args_grammar_backend=getattr(server_args, "grammar_backend", None),
            attention_backend=args.get("attention_backend"),
            mm_attention_backend=args.get("mm_attention_backend"),
            base_gpu_id=self.base_gpu_id,
            tp_size=args.get("tp_size"),
            dp_size=args.get("dp_size"),
        )
        trace_rollout_phase(
            "sglang.launch_server_args",
            replica_rank=self.replica_rank,
            node_rank=self.node_rank,
            log_level=args.get("log_level"),
            qwenvl_processor_debug=qwenvl_debug_enabled,
            attention_backend=args.get("attention_backend"),
            mm_attention_backend=args.get("mm_attention_backend"),
            base_gpu_id=self.base_gpu_id,
            tp_size=args.get("tp_size"),
            dp_size=args.get("dp_size"),
        )
        # For SGLang main branch or version >= 0.5.10
        # The latest main branch of SGLang has wrapped the _launch_subprocesses function inside the Engine class
        if version.parse(sglang.__version__) >= version.parse("0.5.10"):
            from sglang.srt.entrypoints.http_server import Engine

            self.tokenizer_manager, self.template_manager, self.scheduler_info, *_ = Engine._launch_subprocesses(
                server_args=server_args,
                init_tokenizer_manager_func=sglang.srt.entrypoints.engine.init_tokenizer_manager,
                run_scheduler_process_func=sglang.srt.entrypoints.engine.run_scheduler_process,
                run_detokenizer_process_func=sglang.srt.entrypoints.engine.run_detokenizer_process,
            )
        elif version.parse(sglang.__version__) >= version.parse("0.5.7"):
            from sglang.srt.entrypoints.http_server import _launch_subprocesses

            self.tokenizer_manager, self.template_manager, self.scheduler_info, *_ = _launch_subprocesses(
                server_args=server_args,
                init_tokenizer_manager_func=sglang.srt.entrypoints.engine.init_tokenizer_manager,
                run_scheduler_process_func=sglang.srt.entrypoints.engine.run_scheduler_process,
                run_detokenizer_process_func=sglang.srt.entrypoints.engine.run_detokenizer_process,
            )
        else:
            from sglang.srt.entrypoints.http_server import _launch_subprocesses

            self.tokenizer_manager, self.template_manager, self.scheduler_info, *_ = _launch_subprocesses(
                server_args=server_args
            )

        # In multi-node cases, non-zero rank nodes should not launch http server.
        if self.node_rank > 0:
            return

        set_global_state(
            _GlobalState(
                tokenizer_manager=self.tokenizer_manager,
                template_manager=self.template_manager,
                scheduler_info=self.scheduler_info,
            )
        )
        app.is_single_tokenizer_mode = True

        # Set warmup_thread_{kw}args to avoid AttributeError in lifespan function
        app.server_args = server_args
        app.warmup_thread_kwargs = {"server_args": server_args}
        app.warmup_thread_args = (server_args, None, None)

        # Manually add Prometheus middleware before starting server
        # This ensures /metrics endpoint is available immediately
        if server_args.enable_metrics:
            from sglang.srt.utils.common import add_prometheus_middleware

            add_prometheus_middleware(app)

        self._server_port, self._server_task = await run_uvicorn(app, server_args, self._server_address)
        self.tokenizer_manager.server_status = ServerStatus.Up

    async def wake_up(self):
        if self.node_rank != 0:
            return

        if self.rollout_mode == RolloutMode.HYBRID:
            # In hybrid mode, rollout is wake up in `update_weights`
            raise ValueError(f"wake_up not support rollout_mode {self.rollout_mode}")
        elif self.rollout_mode == RolloutMode.COLOCATED:
            # Directly call engine to wake up without sync weights.
            obj = ResumeMemoryOccupationReqInput(tags=["kv_cache", "weights"])
            await self.tokenizer_manager.resume_memory_occupation(obj, None)
            await self.tokenizer_manager.flush_cache()
        elif self.rollout_mode == RolloutMode.STANDALONE:
            # In standalone mode, resume kv_cache if free_cache_engine is enabled
            obj = ResumeMemoryOccupationReqInput(tags=["kv_cache"])
            await self.tokenizer_manager.resume_memory_occupation(obj, None)
            await self.tokenizer_manager.flush_cache()

    @property
    def lora_as_adapter(self) -> bool:
        return (
            self.model_config.lora_rank > 0 or self.model_config.lora.get("rank", 0) > 0
        ) and not self.model_config.lora.get("merge", False)

    async def sleep(self):
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return

        # When using LoRA as adapter (merge=False), only release kv_cache —
        # keep base weights in GPU so we only need to sync adapter deltas.
        # Mirrors the vLLM sleep() pattern in vllm_async_server.py.
        if self.lora_as_adapter:
            tags = ["kv_cache"]
        else:
            tags = ["kv_cache", "weights"]

        if self.rollout_mode == RolloutMode.HYBRID:
            obj = ReleaseMemoryOccupationReqInput(tags=tags)
            await self.tokenizer_manager.release_memory_occupation(obj, None)
        elif self.rollout_mode == RolloutMode.COLOCATED:
            obj = ReleaseMemoryOccupationReqInput(tags=tags)
            await self.tokenizer_manager.release_memory_occupation(obj, None)
        elif self.rollout_mode == RolloutMode.STANDALONE:
            # In standalone mode, resume kv_cache if free_cache_engine is enabled
            obj = ReleaseMemoryOccupationReqInput(tags=["kv_cache"])
            await self.tokenizer_manager.release_memory_occupation(obj, None)

    async def clear_kv_cache(self):
        if self.node_rank == 0:
            await self.tokenizer_manager.flush_cache()

    async def generate(
        self,
        prompt_ids: torch.Tensor,
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        request_contract_proto: Optional[DataProto] = None,
    ) -> TokenOutput:
        """Generate sequence with token-in-token-out."""
        # TODO(@wuxibin): switch to `/generate` http endpoint once multi-modal support ready.
        prompt_contract = build_sglang_prompt_token_contract(
            prompt_ids,
            self.model_config.processor,
            has_image_data=bool(image_data),
            has_video_data=bool(video_data),
        )
        logical_prompt_ids = prompt_contract.logical_prompt_ids
        request_prompt_ids = prompt_contract.request_prompt_ids
        multimodal_surplus = prompt_contract.multimodal_surplus
        _trace_async_skd(
            "sglang.generate_entry",
            request_id=request_id,
            prompt_len=len(logical_prompt_ids),
            request_prompt_len=len(request_prompt_ids),
            request_input_kind="input_ids",
            image_count=_safe_len(image_data),
            video_count=_safe_len(video_data),
            multimodal_surplus=multimodal_surplus,
            sampling_keys=sorted(sampling_params.keys()),
            max_model_len=self.config.max_model_len,
        )
        trace_rollout_phase(
            "sglang.generate_entry",
            request_id=request_id,
            prompt_len=len(logical_prompt_ids),
            request_prompt_len=len(request_prompt_ids),
            image_count=_safe_len(image_data),
            video_count=_safe_len(video_data),
            multimodal_surplus=multimodal_surplus,
            max_model_len=self.config.max_model_len,
        )
        max_possible_tokens = self.config.max_model_len - len(logical_prompt_ids) - 1

        if max_possible_tokens < 0:
            raise ValueError(
                f"Prompt length ({len(logical_prompt_ids)}) exceeds the model's maximum context length "
                f"({self.config.max_model_len})."
            )

        if "max_new_tokens" in sampling_params:
            max_new_tokens = sampling_params.pop("max_new_tokens")
        elif "max_tokens" in sampling_params:
            # support vllm-style 'max_tokens' param
            max_new_tokens = sampling_params.pop("max_tokens")
        else:
            # Cap max_tokens by response_length to ensure tensor alignment,
            # and by remaining budget to prevent OOM in multi-turn rollouts.
            max_new_tokens = min(
                self.config.response_length,
                self.config.prompt_length + self.config.response_length - len(logical_prompt_ids),
            )

        # Clamp max_new_tokens to the valid range [0, max_possible_tokens]
        max_new_tokens = max(0, min(max_new_tokens, max_possible_tokens))

        assert max_new_tokens <= max_possible_tokens, (
            f"max_new_tokens {max_new_tokens} exceeds available context space {max_possible_tokens}"
        )
        sampling_params["max_new_tokens"] = max_new_tokens
        return_logprob = sampling_params.pop("logprobs", False)

        # vLLM-style "prompt_logprobs=K" from the distillation teacher: request
        # input-token logprobs for every position (top-K when K>0, sampled-token
        # logprob only when K==0). Translate to SGLang's per-request logprob API.
        prompt_logprobs = sampling_params.pop("prompt_logprobs", None)
        prompt_logprobs_start_len = sampling_params.pop("prompt_logprobs_start_len", None)
        expected_mm_prefix_surplus = sampling_params.pop("expected_mm_prefix_surplus", None)
        prompt_logprobs_expected_len = sampling_params.pop("prompt_logprobs_expected_len", None)
        teacher_request_contract = None
        if prompt_logprobs is not None:
            (
                teacher_request_contract,
                prompt_logprobs_start_len,
                prompt_logprobs_expected_len,
                expected_mm_prefix_surplus,
            ) = _resolve_teacher_request_contract(
                request_contract_proto,
                prompt_ids=prompt_ids,
                prompt_logprobs_start_len=prompt_logprobs_start_len,
                prompt_logprobs_expected_len=prompt_logprobs_expected_len,
                expected_mm_prefix_surplus=expected_mm_prefix_surplus,
            )
        prompt_start_window = None
        prompt_tail_tokens = None
        if prompt_logprobs_start_len is not None and _ASYNC_SKD_CHUNK_TRACE > 0:
            prompt_start_window = _token_window(logical_prompt_ids, int(prompt_logprobs_start_len))
            prompt_tail_tokens = _token_edges(logical_prompt_ids, head=0, tail=16)
        if prompt_logprobs is not None:
            return_logprob = True
        request_input_kind = "input_ids"

        request_build_t0 = time.monotonic()
        request = {
            "rid": request_id,
            "sampling_params": sampling_params,
            "return_logprob": return_logprob,
            "image_data": image_data,
            # TODO: support video input for sglang
            # video_data=video_data,
            "input_ids": request_prompt_ids,
        }

        if prompt_logprobs is not None:
            request["logprob_start_len"] = prompt_logprobs_start_len or 0
            if prompt_logprobs > 0:
                request["top_logprobs_num"] = prompt_logprobs

        if self.config.enable_rollout_routing_replay:
            request.update({"return_routed_experts": True})

        request_build_ms = (time.monotonic() - request_build_t0) * 1000
        _trace_async_skd(
            "sglang.request_dict_done",
            request_id=request_id,
            elapsed_ms=round(request_build_ms, 1),
            request_input_kind=request_input_kind,
            request_keys=sorted(request.keys()),
            prompt_len=len(logical_prompt_ids),
            request_prompt_len=len(request_prompt_ids),
            multimodal_surplus=multimodal_surplus,
            image_count=_safe_len(image_data),
            return_logprob=return_logprob,
            prompt_logprobs=prompt_logprobs,
            logprob_start_len=prompt_logprobs_start_len,
            top_logprobs_num=request.get("top_logprobs_num"),
            prompt_start_window=prompt_start_window,
            prompt_tail_tokens=prompt_tail_tokens,
        )
        reqinput_t0 = time.monotonic()
        generate_request = GenerateReqInput(**request)
        reqinput_ms = (time.monotonic() - reqinput_t0) * 1000
        _trace_async_skd(
            "sglang.generate_reqinput_done",
            request_id=request_id,
            elapsed_ms=round(reqinput_ms, 1),
            request_input_kind=request_input_kind,
            prompt_len=len(logical_prompt_ids),
            request_prompt_len=len(request_prompt_ids),
            image_count=_safe_len(image_data),
        )

        # Add lora request
        if self.model_config.lora_rank > 0:
            generate_request.lora_path = SGLANG_LORA_NAME

        is_skd_prompt_logprob = prompt_logprobs is not None
        expected_delta_len = None
        if prompt_logprobs_expected_len is not None:
            expected_delta_len = int(prompt_logprobs_expected_len)
        elif prompt_logprobs_start_len is not None:
            expected_delta_len = len(logical_prompt_ids) - prompt_logprobs_start_len - 1
        if is_skd_prompt_logprob:
            _trace_async_skd(
                "sglang.generate_request_begin",
                request_id=request_id,
                request_input_kind=request_input_kind,
                prompt_len=len(logical_prompt_ids),
                request_prompt_len=len(request_prompt_ids),
                max_new_tokens=max_new_tokens,
                return_logprob=return_logprob,
                prompt_logprobs=prompt_logprobs,
                logprob_start_len=prompt_logprobs_start_len,
                expected_delta_len=expected_delta_len,
                prompt_logprobs_expected_len=prompt_logprobs_expected_len,
                expected_mm_prefix_surplus=expected_mm_prefix_surplus,
                multimodal_surplus=multimodal_surplus,
                image_count=_safe_len(image_data),
                video_count=_safe_len(video_data),
                max_model_len=self.config.max_model_len,
            )
        else:
            _trace_async_skd(
                "sglang.generate_request_begin",
                request_id=request_id,
                request_input_kind=request_input_kind,
                prompt_len=len(logical_prompt_ids),
                request_prompt_len=len(request_prompt_ids),
                max_new_tokens=max_new_tokens,
                return_logprob=return_logprob,
                multimodal_surplus=multimodal_surplus,
                image_count=_safe_len(image_data),
                video_count=_safe_len(video_data),
                max_model_len=self.config.max_model_len,
            )
        trace_rollout_phase(
            "sglang.generate_request_begin",
            request_id=request_id,
            prompt_len=len(logical_prompt_ids),
            request_prompt_len=len(request_prompt_ids),
            max_new_tokens=max_new_tokens,
            return_logprob=return_logprob,
            prompt_logprobs=prompt_logprobs,
            multimodal_surplus=multimodal_surplus,
            image_count=_safe_len(image_data),
            video_count=_safe_len(video_data),
            max_model_len=self.config.max_model_len,
        )

        iterator_t0 = time.monotonic()
        generate_iterator = self.tokenizer_manager.generate_request(generate_request, None)
        iterator_ms = (time.monotonic() - iterator_t0) * 1000
        _trace_async_skd(
            "sglang.tokenizer_generate_iterator_ready",
            request_id=request_id,
            elapsed_ms=round(iterator_ms, 1),
            request_input_kind=request_input_kind,
        )
        _trace_async_skd(
            "sglang.tokenizer_generate_await_begin",
            request_id=request_id,
            request_input_kind=request_input_kind,
            prompt_len=len(logical_prompt_ids),
            request_prompt_len=len(request_prompt_ids),
            image_count=_safe_len(image_data),
            return_logprob=return_logprob,
            prompt_logprobs=prompt_logprobs,
            logprob_start_len=prompt_logprobs_start_len,
        )
        generate_t0 = time.monotonic()
        try:
            awaitable = generate_iterator.__anext__()
            if _ASYNC_SKD_TRACE >= 2:
                generate_task = asyncio.create_task(awaitable)
                heartbeat_idx = 0
                while not generate_task.done():
                    try:
                        output = await asyncio.wait_for(asyncio.shield(generate_task), timeout=5.0)
                        break
                    except asyncio.TimeoutError:
                        heartbeat_idx += 1
                        _trace_async_skd(
                            "sglang.tokenizer_generate_await_waiting",
                            request_id=request_id,
                            request_input_kind=request_input_kind,
                            elapsed_ms=round((time.monotonic() - generate_t0) * 1000, 1),
                            heartbeat_idx=heartbeat_idx,
                            prompt_len=len(logical_prompt_ids),
                            request_prompt_len=len(request_prompt_ids),
                            image_count=_safe_len(image_data),
                            return_logprob=return_logprob,
                            prompt_logprobs=prompt_logprobs,
                            logprob_start_len=prompt_logprobs_start_len,
                        )
                else:
                    output = generate_task.result()
            else:
                output = await awaitable
        except Exception as exc:
            generate_ms = (time.monotonic() - generate_t0) * 1000
            _trace_async_skd(
                "sglang.tokenizer_generate_await_error",
                request_id=request_id,
                elapsed_ms=round(generate_ms, 1),
                request_input_kind=request_input_kind,
                error_type=type(exc).__name__,
                error=repr(exc),
            )
            trace_rollout_phase(
                "sglang.generate_request_error",
                request_id=request_id,
                elapsed_ms=round(generate_ms, 1),
                error_type=type(exc).__name__,
            )
            raise
        generate_ms = (time.monotonic() - generate_t0) * 1000
        _trace_async_skd(
            "sglang.tokenizer_generate_await_done",
            request_id=request_id,
            request_input_kind=request_input_kind,
            elapsed_ms=round(generate_ms, 1),
            output_keys=sorted(output.keys()),
        )
        meta_parse_t0 = time.monotonic()
        meta_info = output.get("meta_info", {})
        finish_reason = meta_info.get("finish_reason")
        finish_reason = finish_reason["type"] if finish_reason else None
        meta_parse_ms = (time.monotonic() - meta_parse_t0) * 1000
        _trace_async_skd(
            "sglang.output_meta_parse_done",
            request_id=request_id,
            elapsed_ms=round(meta_parse_ms, 1),
            finish_reason=finish_reason,
            output_ids_len=_safe_len(output.get("output_ids")),
            meta_keys=sorted(meta_info.keys()),
            queue_time=meta_info.get("queue_time"),
            prefill_launch_delay=meta_info.get("prefill_launch_delay"),
            prefill_launch_latency=meta_info.get("prefill_launch_latency"),
            inference_time=meta_info.get("inference_time"),
        )
        raw_compact_prompt_rows = None
        if is_skd_prompt_logprob:
            compact_count_t0 = time.monotonic()
            raw_compact_prompt_rows = _count_compact_prompt_logprob_rows(meta_info, int(prompt_logprobs or 0))
            compact_count_ms = (time.monotonic() - compact_count_t0) * 1000
            _trace_async_skd(
                "sglang.compact_prompt_rows_count_done",
                request_id=request_id,
                elapsed_ms=round(compact_count_ms, 1),
                raw_compact_rows=raw_compact_prompt_rows,
                prompt_logprobs=prompt_logprobs,
            )
            _trace_async_skd(
                "sglang.generate_request_done",
                request_id=request_id,
                request_input_kind=request_input_kind,
                elapsed_ms=round(generate_ms, 1),
                prompt_len=len(prompt_ids),
                output_ids_len=_safe_len(output.get("output_ids")),
                finish_reason=finish_reason,
                input_token_logprobs_len=_safe_len(meta_info.get("input_token_logprobs")),
                input_top_logprobs_len=_safe_len(meta_info.get("input_top_logprobs")),
                compact_prompt_rows=raw_compact_prompt_rows,
                raw_compact_rows=raw_compact_prompt_rows,
                logprob_start_len=prompt_logprobs_start_len,
                expected_delta_len=expected_delta_len,
                prompt_logprobs_expected_len=prompt_logprobs_expected_len,
                expected_mm_prefix_surplus=expected_mm_prefix_surplus,
                queue_time=meta_info.get("queue_time"),
                prefill_launch_delay=meta_info.get("prefill_launch_delay"),
                prefill_launch_latency=meta_info.get("prefill_launch_latency"),
                inference_time=meta_info.get("inference_time"),
                request_sent_to_scheduler_ts=meta_info.get("request_sent_to_scheduler_ts"),
                response_sent_to_client_ts=meta_info.get("response_sent_to_client_ts"),
            )
        else:
            _trace_async_skd(
                "sglang.generate_request_done",
                request_id=request_id,
                request_input_kind=request_input_kind,
                elapsed_ms=round(generate_ms, 1),
                prompt_len=len(prompt_ids),
                output_ids_len=_safe_len(output.get("output_ids")),
                finish_reason=finish_reason,
                queue_time=meta_info.get("queue_time"),
                prefill_launch_delay=meta_info.get("prefill_launch_delay"),
                prefill_launch_latency=meta_info.get("prefill_launch_latency"),
                inference_time=meta_info.get("inference_time"),
                request_sent_to_scheduler_ts=meta_info.get("request_sent_to_scheduler_ts"),
                response_sent_to_client_ts=meta_info.get("response_sent_to_client_ts"),
            )
        trace_rollout_phase(
            "sglang.generate_request_done",
            request_id=request_id,
            elapsed_ms=round(generate_ms, 1),
            prompt_len=len(logical_prompt_ids),
            request_prompt_len=len(request_prompt_ids),
            output_ids_len=_safe_len(output.get("output_ids")),
            finish_reason=finish_reason,
            queue_time=meta_info.get("queue_time"),
            prefill_launch_delay=meta_info.get("prefill_launch_delay"),
            prefill_launch_latency=meta_info.get("prefill_launch_latency"),
            inference_time=meta_info.get("inference_time"),
            image_count=_safe_len(image_data),
            video_count=_safe_len(video_data),
        )
        if return_logprob:
            logprob_parse_t0 = time.monotonic()
            token_ids = list(output.get("output_ids", []))
            output_token_logprobs = meta_info.get("output_token_logprobs") or []
            if output_token_logprobs and len(output_token_logprobs) == len(token_ids):
                log_probs = [float(log_prob) for log_prob, _, _ in output_token_logprobs]
            else:
                # SGLang may return mismatched lengths (e.g. max_new_tokens=0
                # produces a phantom logprob entry with empty output_ids), or
                # an abort may leave an empty logprob payload.
                assert not token_ids, (
                    f"output_token_logprobs length ({len(output_token_logprobs)}) != "
                    f"output_ids length ({len(token_ids)}) for request {request_id}"
                )
                log_probs = []
            logprob_parse_ms = (time.monotonic() - logprob_parse_t0) * 1000
            _trace_async_skd(
                "sglang.output_logprob_parse_done",
                request_id=request_id,
                elapsed_ms=round(logprob_parse_ms, 1),
                token_ids_len=len(token_ids),
                output_token_logprobs_len=_safe_len(output_token_logprobs),
                has_log_probs=log_probs is not None,
            )
        else:
            token_parse_t0 = time.monotonic()
            token_ids = output["output_ids"]
            log_probs = None
            token_parse_ms = (time.monotonic() - token_parse_t0) * 1000
            _trace_async_skd(
                "sglang.output_token_parse_done",
                request_id=request_id,
                elapsed_ms=round(token_parse_ms, 1),
                token_ids_len=_safe_len(token_ids),
            )

        routed_experts = None
        if self.config.enable_rollout_routing_replay:
            routed_t0 = time.monotonic()
            if self.config.skip_tokenizer_init:
                routed_experts = output.get("meta_info", {}).get("routed_experts", None)
            else:
                from sglang.srt.layers.moe.routed_experts_capturer import extract_routed_experts_from_meta_info

                hf_config = self.model_config.hf_config
                if not hasattr(hf_config, "num_hidden_layers") or not hasattr(hf_config, "num_experts_per_tok"):
                    raise AttributeError(
                        "enable_rollout_routing_replay is set, but hf_config is missing "
                        "'num_hidden_layers' or 'num_experts_per_tok'. This feature requires an MoE model "
                        "configuration that defines these attributes."
                    )
                routed_experts = extract_routed_experts_from_meta_info(output).reshape(
                    -1, hf_config.num_hidden_layers, hf_config.num_experts_per_tok
                )
            routed_ms = (time.monotonic() - routed_t0) * 1000
            _trace_async_skd(
                "sglang.routed_experts_extract_done",
                request_id=request_id,
                elapsed_ms=round(routed_ms, 1),
                has_routed_experts=routed_experts is not None,
            )

        extra_fields = {"global_steps": self.global_steps}
        if prompt_logprobs is not None:
            _trace_async_skd(
                "sglang.prompt_logprobs_extract_begin",
                request_id=request_id,
                prompt_logprobs=prompt_logprobs,
                prompt_logprobs_start_len=prompt_logprobs_start_len,
                prompt_logprobs_expected_len=prompt_logprobs_expected_len,
                expected_delta_len=expected_delta_len,
                expected_mm_prefix_surplus=expected_mm_prefix_surplus,
                raw_compact_rows=raw_compact_prompt_rows,
                raw_none_rows=_count_none_prompt_logprob_rows(meta_info, int(prompt_logprobs)),
                prompt_start_window=prompt_start_window,
                prompt_tail_tokens=prompt_tail_tokens,
            )
            extract_t0 = time.monotonic()
            try:
                if prompt_logprobs_start_len is not None and prompt_logprobs_start_len > 0:
                    _extract_skd_delta_prompt_logprobs_sglang(
                        meta_info=meta_info,
                        num_prompt_logprobs=prompt_logprobs,
                        sequence_length=len(logical_prompt_ids),
                        result_dict=extra_fields,
                        prompt_logprobs_start_len=prompt_logprobs_start_len,
                        expected_mm_prefix_surplus=expected_mm_prefix_surplus,
                        expected_logprob_rows=prompt_logprobs_expected_len,
                    )
                else:
                    _extract_prompt_logprobs_sglang(
                        meta_info=meta_info,
                        num_prompt_logprobs=prompt_logprobs,
                        sequence_length=len(logical_prompt_ids),
                        result_dict=extra_fields,
                    )
            except Exception as exc:
                _trace_async_skd(
                    "sglang.prompt_logprobs_extract_error",
                    request_id=request_id,
                    error_type=type(exc).__name__,
                    error=repr(exc),
                    input_token_logprobs_len=_safe_len(meta_info.get("input_token_logprobs")),
                    input_top_logprobs_len=_safe_len(meta_info.get("input_top_logprobs")),
                    raw_compact_rows=raw_compact_prompt_rows,
                    raw_none_rows=_count_none_prompt_logprob_rows(meta_info, int(prompt_logprobs)),
                    prompt_logprobs_start_len=prompt_logprobs_start_len,
                    prompt_logprobs_expected_len=prompt_logprobs_expected_len,
                    expected_mm_prefix_surplus=expected_mm_prefix_surplus,
                    prompt_start_window=prompt_start_window,
                    prompt_tail_tokens=prompt_tail_tokens,
                )
                raise
            extract_ms = (time.monotonic() - extract_t0) * 1000
            extracted_rows = _safe_len(extra_fields.get("prompt_ids"))
            first_row = extra_fields.get("prompt_ids", [[]])[0] if extracted_rows else []
            trimmed_rows = None
            if raw_compact_prompt_rows is not None:
                trimmed_rows = max(raw_compact_prompt_rows - extracted_rows, 0)
            _trace_async_skd(
                "sglang.prompt_logprobs_extract_done",
                request_id=request_id,
                elapsed_ms=round(extract_ms, 1),
                raw_compact_rows=raw_compact_prompt_rows,
                extracted_rows=extracted_rows,
                extracted_width=_safe_len(first_row),
                trimmed_rows=trimmed_rows,
                expected_delta_len=expected_delta_len,
                prompt_logprobs_expected_len=prompt_logprobs_expected_len,
                expected_mm_prefix_surplus=expected_mm_prefix_surplus,
            )
            if teacher_request_contract is not None and extracted_rows != teacher_request_contract.expected_logprob_rows:
                raise ValueError(
                    "Teacher logprob request contract extracted rows diverged after SGLang parsing: "
                    f"extracted_rows={extracted_rows}, expected_rows={teacher_request_contract.expected_logprob_rows}."
                )

        token_output_t0 = time.monotonic()
        token_output = TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            routed_experts=routed_experts,
            stop_reason=finish_reason,
            extra_fields=extra_fields,
        )
        token_output_ms = (time.monotonic() - token_output_t0) * 1000
        _trace_async_skd(
            "sglang.token_output_build_done",
            request_id=request_id,
            elapsed_ms=round(token_output_ms, 1),
            token_ids_len=_safe_len(token_ids),
            has_log_probs=log_probs is not None,
            extra_field_keys=sorted(extra_fields.keys()),
        )
        return token_output

    async def set_global_steps(self, global_steps: int):
        """Set the global steps of the model weights."""
        self.global_steps = global_steps

    async def abort_all_requests(self):
        if self.node_rank != 0:
            return
        await self.tokenizer_manager.pause_generation(PauseGenerationReqInput(mode="abort"))

    async def resume_generation(self):
        if self.node_rank != 0:
            return
        await self.tokenizer_manager.continue_generation(ContinueGenerationReqInput())

    async def start_profile(self, **kwargs):
        if (
            self.profiler_controller.check_enable()
            and self.profiler_controller.check_this_rank()
            and self.profiler_controller.is_discrete_mode()
        ):
            profile_args = build_sglang_profiler_args(
                self.profiler_controller.config, self.profiler_controller.tool_config, self.replica_rank
            )
            await self.tokenizer_manager.start_profile(**profile_args)

    async def stop_profile(self):
        if (
            self.profiler_controller.check_enable()
            and self.profiler_controller.check_this_rank()
            and self.profiler_controller.is_discrete_mode()
        ):
            await self.tokenizer_manager.stop_profile()


class SGLangReplica(RolloutReplica):
    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: HFModelConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
        name_suffix: str = "",
    ):
        super().__init__(
            replica_rank, config, model_config, gpus_per_node, is_reward_model, is_teacher_model, name_suffix
        )
        self.server_class = ray.remote(SGLangHttpServer)

    async def launch_servers(self):
        """Launch http server in each node."""
        assert len(self.workers) == self.world_size, (
            f"worker number {len(self.workers)} not equal to world size {self.world_size}"
        )

        # get (node_id, CUDA_VISIBLE_DEVICES) of all workers
        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (ray.get_runtime_context().get_node_id(), os.environ[visible_devices_keyword])
                )
                for worker in self.workers
            ]
        )
        worker_cuda_visible_devices = [worker_info[1] for worker_info in worker_infos]
        worker_node_ids = [worker_info[0] for worker_info in worker_infos]
        base_gpu_id = 0
        infer_tp = self.config.tensor_model_parallel_size * self.config.data_parallel_size
        replica_world_size = infer_tp * self.config.pipeline_model_parallel_size
        if os.environ.get(f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword}", None):
            logger.warning(f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword} is set True!")
            base_gpu_id = (0 + self.replica_rank * replica_world_size) % self.gpus_per_node
        # create server actor in each node with node affinity and cuda visible devices
        for node_rank in range(self.nnodes):
            workers = self.workers[
                node_rank * self.gpus_per_replica_node : (node_rank + 1) * self.gpus_per_replica_node
            ]
            node_cuda_visible_devices_set = worker_cuda_visible_devices[
                node_rank * self.gpus_per_replica_node : (node_rank + 1) * self.gpus_per_replica_node
            ]
            node_cuda_visible_devices = ",".join(
                map(
                    str,
                    sorted(
                        set(
                            int(device)
                            for worker_devices_set in node_cuda_visible_devices_set
                            for device in worker_devices_set.split(",")
                            if device.strip()
                        )
                    ),
                )
            )

            node_id = worker_node_ids[node_rank * self.gpus_per_replica_node]
            if self.is_reward_model:
                name = f"sglang_server_reward_{self.replica_rank}_{node_rank}{self.name_suffix}"
            elif self.is_teacher_model:
                name = f"sglang_server_teacher_{self.replica_rank}_{node_rank}{self.name_suffix}"
            else:
                name = f"sglang_server_{self.replica_rank}_{node_rank}{self.name_suffix}"
            server = self.server_class.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,
                ),
                runtime_env={
                    "env_vars": {
                        f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword}": "1",
                        visible_devices_keyword: node_cuda_visible_devices,
                    }
                },
                name=name,
                max_concurrency=self.max_concurrency,
            ).remote(
                config=self.config,
                model_config=self.model_config,
                rollout_mode=self.rollout_mode,
                workers=workers,
                replica_rank=self.replica_rank,
                node_rank=node_rank,
                nnodes=self.nnodes,
                cuda_visible_devices=node_cuda_visible_devices,
                base_gpu_id=base_gpu_id,
            )
            self.servers.append(server)

        # launch http server in each node
        master_address, master_port = None, None
        if self.nnodes > 1:
            master_address, master_port = await self.servers[0].get_master_address.remote()
        await asyncio.gather(
            *[
                server.launch_server.remote(master_address=master_address, master_port=master_port)
                for server in self.servers
            ]
        )

        # get http server address from first server
        server_address, server_port = await self.servers[0].get_server_address.remote()
        self._server_handle = self.servers[0]
        self._server_address = (
            f"[{server_address}]:{server_port}"
            if is_valid_ipv6_address(server_address)
            else f"{server_address}:{server_port}"
        )

    async def abort_all_requests(self):
        """Abort all ongoing generation requests on the primary server.

        SGLang control RPCs are only served by the node-rank 0 server for a
        multi-node replica, so avoid broadcasting this call to every server.
        """
        await self.servers[0].abort_all_requests.remote()

    async def resume_generation(self):
        """Resume generation on the primary server after abort_all_requests."""
        await self.servers[0].resume_generation.remote()
