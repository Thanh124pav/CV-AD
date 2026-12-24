#!/bin/bash
#SBATCH --job-name=cv-adaptive-isp
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/data/thanhpv/CV-AD/runs/cv_deep_20261209/adaptive_isp_slurm_%j.log
set -e
cd /mnt/data/thanhpv/CV-AD
source scripts/env.sh

# 1. Quick 2-scene GPU smoke test (verifies DrivoR + 10-module ISP backprop end-to-end)
"$PY" -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
    --smoke \
    --output-dir runs/cv_deep_20261209/adaptive_isp_drivor_smoke

# 2. Full accuracy-oriented training (lambda_c = 0.0)
"$PY" -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
    --epochs 20 \
    --max-stages 5 \
    --lambda-cost 0.0 \
    --output-dir runs/cv_deep_20261209/adaptive_isp_drivor_acc

# 3. Efficiency-oriented training (lambda_c = 0.01, Table 4 trade-off)
"$PY" -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
    --epochs 20 \
    --max-stages 5 \
    --lambda-cost 0.01 \
    --output-dir runs/cv_deep_20261209/adaptive_isp_drivor_eff
