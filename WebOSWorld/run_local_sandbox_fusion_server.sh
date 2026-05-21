#!/usr/bin/env bash
set -euo pipefail

cd /NHNHOME/OSWorld

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-38080}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" WebOSWorld/local_sandbox_fusion_server.py --host "${HOST}" --port "${PORT}"
