#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SGLANG_BIN="${SGLANG_BIN:-/home/sogang_nlpy/miniconda3/envs/VLMeval/bin/sglang}"
MODEL_PATH="${MODEL_PATH:-/NHNHOME/OSWorld/checkpoints/Qwen3-VL-2B-Thinking}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
TP_SIZE="${TP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-8}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.7}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-32}"

ATTENTION_BACKEND="${ATTENTION_BACKEND:-triton}"
MM_ATTENTION_BACKEND="${MM_ATTENTION_BACKEND:-triton_attn}"
LOG_LEVEL="${LOG_LEVEL:-debug}"

CACHE_ROOT="${CACHE_ROOT:-${ROOT_DIR}/.cache/sglang_arm_thinker}"
TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${CACHE_ROOT}/torchinductor}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton}"
TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${CACHE_ROOT}/torch_extensions}"

mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

export CUDA_VISIBLE_DEVICES
export SGLANG_NUMA_BIND_V2="${SGLANG_NUMA_BIND_V2:-0}"
export SGLANG_ENABLE_TORCH_INFERENCE_MODE="${SGLANG_ENABLE_TORCH_INFERENCE_MODE:-1}"
export TORCHINDUCTOR_CACHE_DIR
export TRITON_CACHE_DIR
export TORCH_EXTENSIONS_DIR
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export TORCH_SHOW_CPP_STACKTRACES="${TORCH_SHOW_CPP_STACKTRACES:-1}"

cmd=(
  "${SGLANG_BIN}" serve
  --model-path "${MODEL_PATH}"
  --host "${HOST}"
  --port "${PORT}"
  --trust-remote-code
  --enable-multimodal
  --attention-backend "${ATTENTION_BACKEND}"
  --mm-attention-backend "${MM_ATTENTION_BACKEND}"
  --disable-overlap-schedule
  --disable-piecewise-cuda-graph
  --disable-cuda-graph
  --cuda-graph-max-bs "${CUDA_GRAPH_MAX_BS}"
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --tp-size "${TP_SIZE}"
  --dp-size "${DP_SIZE}"
  --log-level "${LOG_LEVEL}"
)

# Keep parser flags optional. The proven direct-RL launch path relied on
# auto-detection, so only force these during targeted debugging.
if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
  cmd+=(--tool-call-parser "${TOOL_CALL_PARSER}")
fi
if [[ -n "${REASONING_PARSER:-}" ]]; then
  cmd+=(--reasoning-parser "${REASONING_PARSER}")
fi

exec "${cmd[@]}"
