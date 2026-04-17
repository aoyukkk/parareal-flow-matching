#!/usr/bin/env bash
set -euo pipefail

WORLD_SIZE="${1:-2}"
PYTHON_BIN="/data02/home/klz/conda_envs/machine/bin/python"

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
"${PYTHON_BIN}" scripts/run_parareal_gmm.py --system configs/system/single_gpu_debug.yaml --model configs/model/gmm2d_fm.yaml --solver configs/solver/parareal_default.yaml --world-size "${WORLD_SIZE}"