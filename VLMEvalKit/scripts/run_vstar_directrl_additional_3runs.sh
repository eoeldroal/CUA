#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-/home/sogang_nlpy/miniconda3/envs/VLMeval/bin/python}"
CONFIG="${CONFIG:-/NHNHOME/OSWorld/VLMEvalKit/configs/vstarbench_directrl_qwen3vl2b_arm_thinker_sampled.json}"
RUN_ROOT="${RUN_ROOT:-/NHNHOME/OSWorld/runs}"
LOG_ROOT="${LOG_ROOT:-/NHNHOME/OSWorld/external}"
MASTER_LOG="${MASTER_LOG:-${LOG_ROOT}/vlmeval_qwen3vl2b_directrl_vstar_additional_3runs_driver.out}"

mkdir -p "${LOG_ROOT}"
: > "${MASTER_LOG}"

for run in 2 3 4; do
  WORK_DIR="${RUN_ROOT}/vstarbench_directrl_qwen3vl2b_armthinker_sampled_p16_run${run}"
  RUN_LOG="${LOG_ROOT}/vlmeval_qwen3vl2b_directrl_vstar_run${run}.out"

  echo "[run${run}] start" | tee -a "${MASTER_LOG}"

  "${PYTHON_BIN}" run.py \
    --config "${CONFIG}" \
    --work-dir "${WORK_DIR}" \
    --mode all \
    --api-nproc 16 \
    --verbose \
    > "${RUN_LOG}" 2>&1

  echo "[run${run}] finish" | tee -a "${MASTER_LOG}"
done

echo "[all] finished" | tee -a "${MASTER_LOG}"
