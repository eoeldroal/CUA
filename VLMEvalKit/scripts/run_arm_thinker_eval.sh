#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/sogang_nlpy/miniconda3/envs/VLMeval/bin/python}"

: "${CONFIG:?set CONFIG to an absolute VLMEvalKit config path}"
: "${WORK_DIR:?set WORK_DIR to the evaluation output directory}"

MODE="${MODE:-all}"
API_NPROC="${API_NPROC:-16}"

cd "${ROOT_DIR}"

cmd=(
  "${PYTHON_BIN}" run.py
  --config "${CONFIG}"
  --work-dir "${WORK_DIR}"
  --mode "${MODE}"
  --api-nproc "${API_NPROC}"
)

if [[ "${VERBOSE:-1}" == "1" ]]; then
  cmd+=(--verbose)
fi

exec "${cmd[@]}"
