#!/bin/bash
#SBATCH --job-name=cv-late-layer
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/data/thanhpv/CV-AD/runs/cv_deep_20261209/late_layer_slurm_%j.log
set -e
cd /mnt/data/thanhpv/CV-AD
source experiments/env.sh
"$PY" -u experiments/cv_deep/late_layer_interventions.py
