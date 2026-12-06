#!/bin/bash
# GPU environment of the K-family evaluations (results/analysis/kfam/jobs/eval_val_p100.sbatch): the project container
# with a Python virtual environment holding torch (the evaluations used torch 2.5.1+cu121 on a 16 GB P100, fp16).
# usage: p100_env.sh '<command>'   (run from the repository root inside the container)
# Environment: ACORN_REPO (repository), ACORN_WORK (data, caches), ACORN_CONTAINER (Singularity/Apptainer image),
#              ACORN_VENV (virtual environment visible inside the container), optional SINGULARITY (default
#              'singularity') and ACORN_LD_LIBRARY_PATH (extra libraries the venv's Python needs).
SING="${SINGULARITY:-singularity}"
REPO="${ACORN_REPO:?set ACORN_REPO}"
WORK="${ACORN_WORK:?set ACORN_WORK}"
IMG="${ACORN_CONTAINER:?set ACORN_CONTAINER}"
V="${ACORN_VENV:?set ACORN_VENV}"
XLD="${ACORN_LD_LIBRARY_PATH:-}"
cd /tmp
exec "$SING" exec --nv --bind "$WORK" --bind "$REPO" --bind "$V" "$IMG" bash -c "
  H='$REPO'; V='$V'
  export LD_LIBRARY_PATH=\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}$XLD
  export PYTHONPATH=\$H/src AN_ROOT=\$H ACORN_WORK='$WORK' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PATH=\$V/bin:\$PATH
  cd \$H && command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader;
  python -c 'import torch,sys; print(\"python\", sys.version.split()[0], \"torch\", torch.__version__)' && $*"
