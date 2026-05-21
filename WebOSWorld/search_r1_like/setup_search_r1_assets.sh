#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEBOSWORLD_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${WEBOSWORLD_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.venv/bin/python}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Expected PYTHON_BIN=${PYTHON_BIN} to exist and be executable." >&2
  echo "Set PYTHON_BIN explicitly or prepare ${ROOT_DIR}/.venv first." >&2
  exit 1
fi

STUDENT_REPO_ID="${STUDENT_REPO_ID:-Qwen/Qwen3-1.7B}"
TEACHER_REPO_ID="${TEACHER_REPO_ID:-Qwen/Qwen3-8B}"
STUDENT_MODEL_DIR="${STUDENT_MODEL_DIR:-${ROOT_DIR}/checkpoints/Qwen3-1.7B}"
TEACHER_MODEL_DIR="${TEACHER_MODEL_DIR:-${ROOT_DIR}/checkpoints/Qwen3-8B}"
SEARCH_DATA_DIR="${SEARCH_DATA_DIR:-${ROOT_DIR}/data/search_r1_processed_direct}"
RETRIEVER_DATA_DIR="${RETRIEVER_DATA_DIR:-${ROOT_DIR}/data/search_r1_retriever}"
HF_REPO_ID="${HF_REPO_ID:-PeterJinGo/nq_hotpotqa_train}"

mkdir -p "${STUDENT_MODEL_DIR}" "${TEACHER_MODEL_DIR}" "${SEARCH_DATA_DIR}" "${RETRIEVER_DATA_DIR}"
cd "${ROOT_DIR}"

"${PYTHON_BIN}" - <<PY
from huggingface_hub import snapshot_download

downloads = [
    ("${STUDENT_REPO_ID}", "${STUDENT_MODEL_DIR}"),
    ("${TEACHER_REPO_ID}", "${TEACHER_MODEL_DIR}"),
]
for repo_id, local_dir in downloads:
    print(f"[setup_search_r1_assets] downloading {repo_id} -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
    )
PY

"${PYTHON_BIN}" "${SCRIPT_DIR}/preprocess_search_r1_dataset.py" \
  --hf-repo-id "${HF_REPO_ID}" \
  --local-dir "${SEARCH_DATA_DIR}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/local_dense_retriever/download.py" \
  --save-path "${RETRIEVER_DATA_DIR}"

if [[ -f "${RETRIEVER_DATA_DIR}/part_aa" && -f "${RETRIEVER_DATA_DIR}/part_ab" && ! -f "${RETRIEVER_DATA_DIR}/e5_Flat.index" ]]; then
  cat "${RETRIEVER_DATA_DIR}"/part_* > "${RETRIEVER_DATA_DIR}/e5_Flat.index"
fi

if [[ -f "${RETRIEVER_DATA_DIR}/wiki-18.jsonl.gz" && ! -f "${RETRIEVER_DATA_DIR}/wiki-18.jsonl" ]]; then
  gzip -d -f "${RETRIEVER_DATA_DIR}/wiki-18.jsonl.gz"
fi
