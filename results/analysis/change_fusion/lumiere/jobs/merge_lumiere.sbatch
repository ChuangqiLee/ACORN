#!/bin/bash
#SBATCH --partition=cpu  # adapt to your cluster
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# Joins the shards of one run x protocol into runs/<run>/eval_lumiere/<protocol>/lumiere_<protocol>_cases.csv.
# usage: sbatch --dependency=afterok:<shard jobs> --job-name=an-lum-mrg-<run>-<protocol> --output=<lumiere>/logs/merge_<run>_<protocol>-%j.log merge_lumiere.sbatch <run> <protocol>
R=${1:?run}; P=${2:?protocol}
H="${ACORN_REPO:?set ACORN_REPO}"
L=$H/results/analysis/change_fusion/lumiere
bash $H/results/analysis/kfam/jobs/ctr.sh "export CUDA_VISIBLE_DEVICES= && python -B $L/infer_lumiere.py --run runs/K_brats2024_gli_$R --protocol $P --merge --open-log $L/logs/opened_files_merge_${R}_${P}_\${SLURM_JOB_ID}.txt"
