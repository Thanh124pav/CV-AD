#!/usr/bin/env bash
# End-to-End Algorithm A Training & Benchmark Suite on GPU Server (with W&B logging)
#
# Trains and compares multiple Algorithm A candidates end-to-end on frozen DrivoR,
# logging ranking quality (both-valid OOC, all OOC, native, tau/spearman) AND top-1
# selection / regret / safety metrics (top1_regret_pdms, selected_oracle_pdms,
# top1_invalid_rate, top1_near_best_rate, log-cluster bootstrap 95% CIs) to W&B.
#
# Usage:
#   bash scripts/run_algo_a_e2e_benchmark.sh              # Full benchmark suite
#   bash scripts/run_algo_a_e2e_benchmark.sh --smoke      # Fast 2-scene GPU sanity check
#   bash scripts/run_algo_a_e2e_benchmark.sh --no-wandb   # Run without W&B logging

set -euo pipefail

PROJECT_DIR="${CV_AD_ROOT:-/mnt/data/thanhpv/CV-AD}"
cd "$PROJECT_DIR"

# Load server Python/NAVSIM environment
source scripts/env.sh

# Load WANDB_API_KEY and WANDB_PROJECT from .env if present
if [[ -f ".env" ]]; then
  set -a
  source .env
  set +a
fi

SMOKE_FLAG=""
WANDB_FLAG=""
EPOCHS=20
MAX_STAGES=5
SEED=42

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      SMOKE_FLAG="--smoke"
      EPOCHS=2
      shift
      ;;
    --no-wandb)
      WANDB_FLAG="--no-wandb"
      shift
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

TIMESTAMP="$(date -u +%Y%m%d_%H%M%S)"
SUITE_NAME="algo_a_e2e_${TIMESTAMP}"
SUITE_DIR="${PROJECT_DIR}/runs/cv_deep_20261209/${SUITE_NAME}"
WANDB_PROJECT="${WANDB_PROJECT:-cv-ad-visual-interactions}"
WANDB_GROUP="${WANDB_GROUP:-${SUITE_NAME}}"

mkdir -p "$SUITE_DIR"
echo "======================================================================"
echo " CV-AD Algorithm A End-to-End Benchmark Suite"
echo " Suite dir:     $SUITE_DIR"
echo " W&B project:   $WANDB_PROJECT | group: $WANDB_GROUP"
echo " Epochs:        $EPOCHS | Max stages: $MAX_STAGES | Seed: $SEED"
echo "======================================================================"

# 1. Clean DrivoR Baseline + Oracle Pool Upper Bound + DrivoR-Reaction Rerankers (HGB / LGBM / CatBoost)
echo "[1/5] Running Clean Baseline + DrivoR-Reaction Rerankers (HGB / LightGBM / CatBoost)..."
"$PY" -u experiments/patch_actions_cv/train_drivor_reranker_e2e_gpu.py \
  --output-dir "${SUITE_DIR}/rerankers" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_GROUP" \
  --seed "$SEED" \
  $SMOKE_FLAG $WANDB_FLAG

# 2. AdaptiveISP (NeurIPS 2024) — Global 4-Camera, Joint E2E Balanced (lambda_c = 0.0)
echo "[2/5] Training AdaptiveISP Global (Accuracy / Joint E2E, lambda_c=0.0)..."
"$PY" -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
  --method-name "adaptive_isp_global_joint" \
  --output-dir "${SUITE_DIR}/adaptive_isp_global_joint" \
  --epochs "$EPOCHS" \
  --max-stages "$MAX_STAGES" \
  --lambda-cost 0.0 \
  --regret-weight 1.0 \
  --invalid-weight 0.5 \
  --select-by joint_e2e \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_GROUP" \
  --seed "$SEED" \
  $SMOKE_FLAG $WANDB_FLAG

# 3. AdaptiveISP — Efficiency-Oriented (lambda_c = 0.01, Table 4 trade-off)
echo "[3/5] Training AdaptiveISP Global (Efficiency-oriented, lambda_c=0.01)..."
"$PY" -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
  --method-name "adaptive_isp_global_eff" \
  --output-dir "${SUITE_DIR}/adaptive_isp_global_eff" \
  --epochs "$EPOCHS" \
  --max-stages "$MAX_STAGES" \
  --lambda-cost 0.01 \
  --regret-weight 1.0 \
  --invalid-weight 0.5 \
  --select-by joint_e2e \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_GROUP" \
  --seed "$((SEED + 1))" \
  $SMOKE_FLAG $WANDB_FLAG

# 4. AdaptiveISP — Per-Camera ISP Parameters (front/back/left/right adapt independently)
echo "[4/5] Training AdaptiveISP Per-Camera (lambda_c=0.0, per-camera params)..."
"$PY" -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
  --method-name "adaptive_isp_per_camera" \
  --output-dir "${SUITE_DIR}/adaptive_isp_per_camera" \
  --epochs "$EPOCHS" \
  --max-stages "$MAX_STAGES" \
  --lambda-cost 0.0 \
  --per-camera-params \
  --regret-weight 1.0 \
  --invalid-weight 0.5 \
  --select-by joint_e2e \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_GROUP" \
  --seed "$((SEED + 2))" \
  $SMOKE_FLAG $WANDB_FLAG

# 5. AdaptiveISP — Top-1 Regret & Safety Focused (higher regret + invalid weights)
echo "[5/5] Training AdaptiveISP Top-1 Regret-Focused (regret_weight=2.5, invalid_weight=1.0)..."
"$PY" -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
  --method-name "adaptive_isp_regret_focus" \
  --output-dir "${SUITE_DIR}/adaptive_isp_regret_focus" \
  --epochs "$EPOCHS" \
  --max-stages "$MAX_STAGES" \
  --lambda-cost 0.0 \
  --regret-weight 2.5 \
  --invalid-weight 1.0 \
  --select-by joint_e2e \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_GROUP" \
  --seed "$((SEED + 3))" \
  $SMOKE_FLAG $WANDB_FLAG

# Aggregate all E2E results into LEADERBOARD.md, leaderboard.json, and a W&B Summary Table
echo "Aggregating End-to-End Leaderboard -> ${SUITE_DIR}/LEADERBOARD.md ..."
"$PY" -u experiments/patch_actions_cv/summarize_algo_a_leaderboard.py \
  --suite-dir "$SUITE_DIR" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_GROUP" \
  $WANDB_FLAG

echo "DONE! Full E2E Leaderboard saved to: ${SUITE_DIR}/LEADERBOARD.md"
