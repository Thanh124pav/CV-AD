#!/bin/bash
#SBATCH --job-name=cv-paper
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/data/thanhpv/CV-AD/runs/cv_deep_20261209/paper_visual_interactions_20261211/slurm_%j.log
set -euo pipefail
cd /mnt/data/thanhpv/CV-AD
source experiments/env.sh
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=2
exec "$PY" -u runs/cv_deep_20261209/paper_visual_interactions_20261211/code_snapshot_v2/paper_cv_pipeline.py
