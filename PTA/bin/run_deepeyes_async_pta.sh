#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export ENV_FILE="${ENV_FILE:-${ROOT_DIR}/.env}"
export QWEN3_VL_2B_PATH="${QWEN3_VL_2B_PATH:-${ROOT_DIR}/checkpoints/Qwen3-VL-2B-Thinking}"
export QWEN3_VL_TEACHER_PATH="${QWEN3_VL_TEACHER_PATH:-${ROOT_DIR}/checkpoints/Qwen3-VL-32B-Thinking}"
export DEEPEYES_DATA_DIR="${DEEPEYES_DATA_DIR:-${ROOT_DIR}/data/DeepEyes-Datasets-47k}"
export RUN_DIR="${RUN_DIR:-${ROOT_DIR}/checkpoints/${PROJECT_NAME:-verl_deepeyes_qwen3_vl_tool}/${EXPERIMENT_NAME:-qwen3_vl_2b_to_8b_async_skd_chart_only}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${ROOT_DIR}/cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${ROOT_DIR}/cache/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ROOT_DIR}/cache/torch_extensions}"
exec bash "${ROOT_DIR}/PTA/DeepEyes/deepeyes_async_skd/run_qwen3_vl_deepeyes_async_pta.sh" "$@"
