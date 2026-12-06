#!/bin/bash
# usage: container_cpu.sh <bash script run inside the container> -- the project container on a CPU node.
# Environment: ACORN_REPO (repository root; default derived from the location of this script), ACORN_WORK (work root,
# bound into the container), ACORN_CONTAINER (Singularity / Apptainer image), ACORN_VENV (Python virtual environment
# visible inside the container), SINGULARITY (default: singularity).
H="${ACORN_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
W="${ACORN_WORK:?set ACORN_WORK}"
IMG="${ACORN_CONTAINER:?set ACORN_CONTAINER}"
VENV="${ACORN_VENV:?set ACORN_VENV}"
SING="${SINGULARITY:-singularity}"
mkdir -p "$W/tmp"
cd /tmp
exec $SING exec --bind "$W:$W" --bind "$H:$H" "$IMG" bash -c "
  source $VENV/bin/activate && export ACORN_REPO=$H ACORN_WORK=$W TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1 &&
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 &&
  bash $1"
