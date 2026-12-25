#!/bin/bash
#SBATCH --job-name=cv-algo-a-e2e
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/data/thanhpv/CV-AD/runs/cv_deep_20261209/algo_a_e2e_slurm_%j.log
set -euo pipefail
cd /mnt/data/thanhpv/CV-AD
bash scripts/run_algo_a_e2e_benchmark.sh "$@"
