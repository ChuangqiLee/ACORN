#!/bin/bash
#SBATCH --partition=cpu  # adapt to your cluster
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# LUMIERE cache build, one protocol, CPU, project container (results/analysis/kfam/jobs/ctr.sh).
# usage: sbatch --job-name=an-lum-cache-<protocol> --output=<lumiere>/logs/cache_<protocol>-%j.log cache_lumiere.sbatch <coreg|as_stored>
P=${1:?protocol}
H="${ACORN_REPO:?set ACORN_REPO}"
L=$H/results/analysis/change_fusion/lumiere
bash $H/results/analysis/kfam/jobs/ctr.sh "export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 &&
  date && python -B $L/build_cache.py --protocol $P --workers 16 --open-log $L/logs/opened_files_cache_${P}_\${SLURM_JOB_ID}.txt &&
  python -B $L/build_cache.py --protocol $P --finalize --open-log $L/logs/opened_files_cache_${P}_\${SLURM_JOB_ID}.txt && date"
