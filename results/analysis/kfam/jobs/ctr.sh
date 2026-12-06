#!/bin/bash
# Run a command inside the project container (CPU unless --nv): cwd = the repository, PYTHONPATH = <repo>/src,
# AN_ROOT = <repo> (configs, split manifests, runs/).
# Environment: ACORN_REPO (repository root; default derived from the location of this script), ACORN_WORK (work root,
# bound into the container), ACORN_CONTAINER (Singularity / Apptainer image), ACORN_VENV (Python virtual environment
# visible inside the container), SINGULARITY (default: singularity).
# usage: ctr.sh [--nv] '<shell command>'
H="${ACORN_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
W="${ACORN_WORK:?set ACORN_WORK}"
IMG="${ACORN_CONTAINER:?set ACORN_CONTAINER}"
VENV="${ACORN_VENV:?set ACORN_VENV}"
SING="${SINGULARITY:-singularity}"
NV=""; [ "$1" = "--nv" ] && { NV="--nv"; shift; }
mkdir -p "$W/tmp"
cd /tmp
exec $SING exec $NV --bind "$W:$W" --bind "$H:$H" "$IMG" bash -c "
  source $VENV/bin/activate && cd $H &&
  export ACORN_REPO=$H ACORN_WORK=$W PYTHONPATH=$H/src AN_ROOT=$H PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/tmp &&
  export OMP_NUM_THREADS=\${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=\${MKL_NUM_THREADS:-4} &&
  $*"
