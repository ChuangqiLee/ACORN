#!/bin/bash
#SBATCH --partition=gpu  # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# BraTS parity check of the LUMIERE wrapper for one run (infer_lumiere.py --parity): BraTS-GLI-00060-100 / -101
# (validation role) in the LUMIERE layout must reproduce the stored K-family validation readings (same GPU type and
# precision as the stored evaluation, fp16): pred_empty equal and vol_pred_ml within half a voxel for 2 cases x 15
# subsets (a dedicated network: the subsets containing its input) x 3 regions; exit 3 otherwise (the inference jobs
# depend on this job with afterok).
# usage: sbatch --job-name=an-lum-par-<run> --output=<lumiere>/logs/parity_<run>-%j.log parity_lumiere.sbatch <run>
R=${1:?run}
L="${ACORN_REPO:?set ACORN_REPO}/results/analysis/change_fusion/lumiere"
bash $L/jobs/p100_env.sh "python -u $L/infer_lumiere.py --run runs/K_brats2024_gli_$R --parity --device cuda --amp fp16 --workers 3 --parity-out $L/logs/parity --open-log $L/logs/opened_files_parity_${R}_\${SLURM_JOB_ID}.txt"
