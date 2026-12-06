#!/bin/bash
#SBATCH --partition=gpu  # adapt to your cluster
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
# K-family training of one experiment inside the project container (ctr.sh; environment variables listed there;
# ACORN_REPO must be set because Slurm runs a copy of this script). usage:
#   sbatch --job-name=kfam-<exp> --output=logs/train_<exp>-%j.log train_k.sbatch <exp_id>
# resumes from runs/<exp_id>/ckpt_last.pt when present (resubmit the same line after a time-limit kill)
H="${ACORN_REPO:?set ACORN_REPO}"
bash "$H/results/analysis/kfam/jobs/ctr.sh" --nv "bash $H/results/analysis/kfam/jobs/inner_train_k.sh $1"
