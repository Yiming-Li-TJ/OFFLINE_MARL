#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${MOPO_PYTHON:-python}"

cd "$ROOT"

if [[ -n "${MUJOCO_BIN:-}" ]]; then
  export LD_LIBRARY_PATH="${MUJOCO_BIN}:${LD_LIBRARY_PATH:-}"
fi
export D4RL_SUPPRESS_IMPORT_ERROR=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

"$PYTHON" run_pipeline.py --config Policy.configs.hopper_random_base "$@"
