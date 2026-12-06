#!/bin/bash
#SBATCH --partition=gpu  # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
# LUMIERE readings of one run, one protocol, one shard (infer_lumiere.py; GPU, fp16 as the K-family evaluations).
# usage: sbatch --dependency=afterok:<cache>:<parity> --job-name=an-lum-inf-<run>-<protocol>-<i> \
#          --output=<lumiere>/logs/infer_<run>_<protocol>_<i>of<n>-%j.log infer_lumiere.sbatch <run> <protocol> <i>/<n>
R=${1:?run}; P=${2:?protocol}; S=${3:-0/1}
L="${ACORN_REPO:?set ACORN_REPO}/results/analysis/change_fusion/lumiere"
T=$(echo $S | tr / o)
bash $L/jobs/p100_env.sh "python -u $L/infer_lumiere.py --run runs/K_brats2024_gli_$R --protocol $P --shard $S --device cuda --amp fp16 --workers 3 --open-log $L/logs/opened_files_infer_${R}_${P}_${T}_\${SLURM_JOB_ID}.txt"
