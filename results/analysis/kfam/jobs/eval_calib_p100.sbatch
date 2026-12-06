#!/bin/bash
#SBATCH --partition=gpu  # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=7
#SBATCH --mem=32G
# CALIBRATION-role evaluation of the selected checkpoint of a K run on a 16 GB GPU (P100 in the paper), fp16 autocast
# (the validation-evaluation path), inside the project container. Protocols: inner_eval_calib.sh. Never the test role.
# usage: sbatch [--dependency=afterok:<val-eval job>] --job-name=kfam-ca-<exp minus K_> \
#          --output=logs/evalcalib_<exp>-%j.log eval_calib_p100.sbatch <exp> [amp: fp16 | off]
# Environment: ACORN_REPO (repository root), ACORN_WORK (work root), ACORN_CONTAINER (Singularity / Apptainer image),
# ACORN_VENV (evaluation virtual environment, prepended to PATH), optional ACORN_LD_LIBRARY_PATH, SINGULARITY.
H="${ACORN_REPO:?set ACORN_REPO}"
W="${ACORN_WORK:?set ACORN_WORK}"
IMG="${ACORN_CONTAINER:?set ACORN_CONTAINER}"
V="${ACORN_VENV:?set ACORN_VENV}"
SING="${SINGULARITY:-singularity}"
XLD="${ACORN_LD_LIBRARY_PATH:-}"
cd /tmp
exec $SING exec --nv --bind "$W:$W" --bind "$H:$H" "$IMG" bash -c "
  export LD_LIBRARY_PATH=\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}$XLD
  export ACORN_REPO=$H ACORN_WORK=$W PYTHONPATH=$H/src AN_ROOT=$H PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PATH=$V/bin:\$PATH
  cd $H && bash $H/results/analysis/kfam/jobs/inner_eval_calib.sh $1 ${2:-fp16}"
