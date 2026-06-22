#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RETRIEVER_DATA_DIR="${RETRIEVER_DATA_DIR:-${ROOT_DIR}/data/search_r1_retriever}"
export FAISS_GPU="${FAISS_GPU:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec bash "${ROOT_DIR}/PTA/search_r1_like/run_local_pta_retrieval_server.sh" "$@"
