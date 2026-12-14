#!/bin/bash
#SBATCH --job-name=cv-independent
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/data/thanhpv/CV-AD/runs/cv_deep_20261209/independent_logs_20261213/slurm_%j.log
set -euo pipefail
cd /mnt/data/thanhpv/CV-AD
source experiments/env.sh
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=2
exec "$PY" -u runs/cv_deep_20261209/independent_logs_20261213/code_v1/independent_run.py pipeline
