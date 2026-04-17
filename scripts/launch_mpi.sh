#!/usr/bin/env bash
set -euo pipefail

WORLD_SIZE="${1:-4}"
SYSTEM_CONFIG="${2:-configs/system/cluster_8x4090.yaml}"
MODEL_CONFIG="${3:-configs/model/gmm2d_fm.yaml}"
SOLVER_CONFIG="${4:-configs/solver/parareal_default.yaml}"
EXTRA_ARGS=("${@:5}")
PYTHON_BIN="/data02/home/klz/conda_envs/machine/bin/python"

if ! command -v mpirun >/dev/null 2>&1; then
  echo "mpirun is not available on this host." >&2
  exit 1
fi

if ! "${PYTHON_BIN}" -c "import mpi4py" >/dev/null 2>&1; then
  echo "mpi4py is not installed in ${PYTHON_BIN}." >&2
  exit 1
fi

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
mpirun \
  --bind-to none \
  --mca pml ob1 \
  --mca btl self,vader,tcp \
  --mca btl_tcp_if_exclude lo,docker0 \
  --mca btl_openib_warn_no_device_params_found 0 \
  -np "${WORLD_SIZE}" \
  "${PYTHON_BIN}" scripts/run_parareal_gmm.py --system "${SYSTEM_CONFIG}" --model "${MODEL_CONFIG}" --solver "${SOLVER_CONFIG}" "${EXTRA_ARGS[@]}"