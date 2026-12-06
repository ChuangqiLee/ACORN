#!/bin/bash
#SBATCH --partition=gpu  # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=7
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --open-mode=append
# Test-role evaluation of the selected checkpoint of one BraTS K run on one GPU (16 GB P100 in the original runs,
# fp16 autocast), the same path as the validation and calibration evaluations, inside the project container.
# Protocols: inner_eval_spine.sh.
# Environment: ACORN_REPO (repository), ACORN_WORK (work root), ACORN_CONTAINER (Singularity image), ACORN_VENV (Python
# environment with torch inside the container), optional SINGULARITY (binary) and ACORN_LD_LIBRARY_PATH.
# usage: sbatch --job-name=an-spine-<short> --output=<spine_eval>/logs/spine_<exp>_<protocols>-%j.log \
#          eval_spine_p100.sbatch <exp> <protocol> [<protocol>]
H="${ACORN_REPO:?set ACORN_REPO}"
W="${ACORN_WORK:?set ACORN_WORK}"
IMG="${ACORN_CONTAINER:?set ACORN_CONTAINER}"
V="${ACORN_VENV:?set ACORN_VENV}"
SING="${SINGULARITY:-singularity}"
LDL=""
[ -n "${ACORN_LD_LIBRARY_PATH:-}" ] && LDL="export LD_LIBRARY_PATH=\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}$ACORN_LD_LIBRARY_PATH;"
cd /tmp
exec $SING exec --nv --bind "$W" --bind "$H" --bind "$V" "$IMG" bash -c "
  $LDL
  export PYTHONPATH=$H/src AN_ROOT=$H PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PATH=$V/bin:\$PATH
  export ACORN_REPO=$H ACORN_WORK=$W
  cd $H && bash $H/results/analysis/change_fusion/spine_eval/inner_eval_spine.sh $*"
