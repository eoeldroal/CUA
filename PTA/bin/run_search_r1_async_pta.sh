#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
exec bash "${ROOT_DIR}/PTA/search_r1_like/run_qwen3_search_async_pta.sh" "$@"
