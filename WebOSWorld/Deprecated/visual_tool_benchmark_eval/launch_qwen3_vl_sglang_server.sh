#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-/NHNHOME/OSWorld/checkpoints/Qwen3-VL-2B-Thinking}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
TP_SIZE="${TP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-8}"
NCCL_PORT="${NCCL_PORT:-32000}"

CACHE_ROOT="${CACHE_ROOT:-${ROOT_DIR}/.cache/visual_tool_benchmark_eval/sglang}"
DEEPEYES_CONFIG="${DEEPEYES_CONFIG:-${ROOT_DIR}/recipe/deepeyes/configs/deepeyes_multiturn_grpo.yaml}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${SCRIPT_DIR}/.generated_deepeyes_chat_template.jinja}"

MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.80}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-256}"
MAX_QUEUED_REQUESTS="${MAX_QUEUED_REQUESTS:-8192}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-24580}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-32768}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
PREFILL_MAX_REQUESTS="${PREFILL_MAX_REQUESTS:-64}"
LOAD_BALANCE_METHOD="${LOAD_BALANCE_METHOD:-round_robin}"

ATTENTION_BACKEND="${ATTENTION_BACKEND:-triton}"
MM_ATTENTION_BACKEND="${MM_ATTENTION_BACKEND:-triton_attn}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
REASONING_PARSER="${REASONING_PARSER:-qwen3-thinking}"
LOG_LEVEL="${LOG_LEVEL:-info}"

mkdir -p "${CACHE_ROOT}/tmp" "${CACHE_ROOT}/triton" "${CACHE_ROOT}/torchinductor" "${CACHE_ROOT}/xdg"

"${PYTHON_BIN}" - <<PY
from pathlib import Path
import yaml

deepeyes_config = Path(${DEEPEYES_CONFIG@Q})
chat_template = Path(${CHAT_TEMPLATE@Q})
with deepeyes_config.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
template = cfg["actor_rollout_ref"]["model"]["custom_chat_template"]
chat_template.write_text(template + ("\n" if not template.endswith("\n") else ""), encoding="utf-8")
PY

export CUDA_VISIBLE_DEVICES
export TMPDIR="${CACHE_ROOT}/tmp"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"

exec "${PYTHON_BIN}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --data-parallel-size "${DP_SIZE}" \
  --load-balance-method "${LOAD_BALANCE_METHOD}" \
  --nccl-port "${NCCL_PORT}" \
  --mem-fraction-static "${MEM_FRACTION_STATIC}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --max-queued-requests "${MAX_QUEUED_REQUESTS}" \
  --context-length "${CONTEXT_LENGTH}" \
  --max-total-tokens "${MAX_TOTAL_TOKENS}" \
  --prefill-max-requests "${PREFILL_MAX_REQUESTS}" \
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}" \
  --chat-template "${CHAT_TEMPLATE}" \
  --enable-multimodal \
  --trust-remote-code \
  --tool-call-parser "${TOOL_CALL_PARSER}" \
  --reasoning-parser "${REASONING_PARSER}" \
  --attention-backend "${ATTENTION_BACKEND}" \
  --mm-attention-backend "${MM_ATTENTION_BACKEND}" \
  --log-level "${LOG_LEVEL}"
