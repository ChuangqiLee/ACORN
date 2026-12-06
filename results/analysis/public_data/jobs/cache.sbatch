#!/bin/bash
#SBATCH --job-name=kfam-cache
#SBATCH --partition=cpu  # adapt to your cluster
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=logs/kfam_cache-%j.log
# Build the K-family caches on a CPU node inside the project container (container_cpu.sh; environment variables listed
# there; ACORN_REPO must be set because Slurm runs a copy of this script). DATASETS selects the datasets.
H="${ACORN_REPO:?set ACORN_REPO}"
export DATASETS="${DATASETS:-msd_task01 brats2024_gli}" NW=30
bash "$H/results/analysis/public_data/jobs/container_cpu.sh" "$H/results/analysis/public_data/jobs/inner_cache.sh"
