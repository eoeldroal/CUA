#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

RETRIEVER_DATA_DIR="${RETRIEVER_DATA_DIR:-${ROOT_DIR}/data/search_r1_retriever}"
INDEX_PATH="${INDEX_PATH:-${RETRIEVER_DATA_DIR}/e5_Flat.index}"
CORPUS_PATH="${CORPUS_PATH:-${RETRIEVER_DATA_DIR}/wiki-18.jsonl}"
TOPK="${TOPK:-3}"
RETRIEVER_NAME="${RETRIEVER_NAME:-e5}"
RETRIEVER_MODEL="${RETRIEVER_MODEL:-intfloat/e5-base-v2}"
FAISS_GPU="${FAISS_GPU:-1}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

ARGS=(
  --index_path "${INDEX_PATH}"
  --corpus_path "${CORPUS_PATH}"
  --topk "${TOPK}"
  --retriever_name "${RETRIEVER_NAME}"
  --retriever_model "${RETRIEVER_MODEL}"
  --host "${HOST}"
  --port "${PORT}"
)

if [[ "${FAISS_GPU}" == "1" || "${FAISS_GPU}" == "true" || "${FAISS_GPU}" == "TRUE" ]]; then
  ARGS+=(--faiss_gpu)
fi

"${PYTHON_BIN}" "${SCRIPT_DIR}/local_dense_retriever/retrieval_server.py" "${ARGS[@]}" "$@"
