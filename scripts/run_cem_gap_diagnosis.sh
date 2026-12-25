#!/usr/bin/env bash
# =============================================================================
# H100 Parallel Multi-Job Orchestrator: Complete In-Bank vs. E2E CEM Research Suite
# =============================================================================
# Designed for an 80GB H100 where ~20GB VRAM is already used by another job:
#   - Respects existing GPU jobs (never kills or OOMs them; keeps >=3GB free safety buffer)
#   - Launches up to 6 concurrent productive GPU workers (sharded Zoo E2E sweep +
#     Stage-Swap Factorial & Iter 0..5 Goodhart Trace + Entropy-Guided Branching
#     Failure-Mode Miner + AdaptiveISP E2E Diagnosis) to utilize the remaining
#     ~60GB VRAM and push total H100 VRAM occupancy >= 90% for fast turnaround!
#
# Research Pillars Covered:
#   [Pillar 1] Does optimizing legacy ranking metrics (pairwise, top-1 regret)
#              improve E2E CEM, or trigger Goodhart inversion?
#              -> Full Alpha-Sweep (0.1..1.0) across Algorithm A Zoo on val & test
#   [Pillar 2] Which NEW metrics align with E2E (Long-Term Pairwise Ranking,
#              Long-Term Top-1 Regret, Elite-8 CVaR, Local Anchor-Basin Acc,
#              Centroid Collapse Gap, Safety-Penalized Utility)?
#              -> Cross-Model Metric Alignment & Model-Selection Regret Benchmark
#   [Pillar 3] Failure-Mode Mining without combinatorial blowup:
#              -> High-Entropy Gate (top 25% frames, max 5/log) -> Top-K diverse
#                 trajectories -> Paired CEM Rollouts -> Long-Term Log-Horizon
#                 Evaluation -> Structured Failure-Mode Dataset + W&B Artifact
#   [Pillar 4] Full Algorithm A Zoo E2E Benchmark with complete traceback:
#              -> LightGBM (Huber, LambdaRank, Tail-Weighted, CEM-Safe DualHead),
#                 XGBoost (Reg, Rank), CatBoost, HistGB, Neural/Ensemble,
#                 AdaptiveISP (global & per-camera), Postsearch Guarded/Raw
#
# Usage:
#   # Full H100 parallel run (default: saturates >=90% VRAM safely):
#   bash scripts/run_cem_gap_diagnosis.sh
#
#   # Fast 15-scene smoke test before launching full run:
#   MAX_SCENES=15 bash scripts/run_cem_gap_diagnosis.sh
#
#   # Zero-GPU instant offline correlation audit only (~30s):
#   RUN_PROFILE="offline" bash scripts/run_cem_gap_diagnosis.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Load .env (WANDB_API_KEY, WANDB_ENTITY, etc.) if present
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

RUN_PROFILE="${RUN_PROFILE:-h100_full}"          # h100_full | offline | smoke
MAX_SCENES="${MAX_SCENES:-0}"                    # 0 = all scenes
ORACLE_WORKERS="${ORACLE_WORKERS:-4}"
TARGET_VRAM_FRAC="${TARGET_VRAM_FRAC:-0.92}"     # Global H100 occupancy target (>=90%)
ZOO_SHARDS="${ZOO_SHARDS:-2}"                    # Parallel GPU shards per split
ENTROPY_TOP_PCT="${ENTROPY_TOP_PCT:-0.25}"
MAX_BRANCHES_PER_LOG="${MAX_BRANCHES_PER_LOG:-5}"
BRANCH_K="${BRANCH_K:-4}"
HORIZON_STEPS="${HORIZON_STEPS:-3}"
UPLOAD_ARTIFACT="${UPLOAD_ARTIFACT:-1}"
RUN_VISUAL_RETRAIN="${RUN_VISUAL_RETRAIN:-0}"    # Set 1 to also retrain joint-E2E AdaptiveISP & DrivoR-Reaction in parallel

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/runs/cem_gap_suite_${STAMP}}"
ALGO_A_RUN="${ALGO_A_RUN:-${PROJECT_ROOT}/runs/algorithm_a_20261225}"
ZOO_DIR="${ZOO_DIR:-${ALGO_A_RUN}/zoo_${STAMP}}"
ISP_CKPT_GLOBAL="${ISP_CKPT_GLOBAL:-${PROJECT_ROOT}/runs/adaptive_isp_1h_20261225/full_1105/global_accuracy/best_val.pt}"
ISP_CKPT_PERCAM="${ISP_CKPT_PERCAM:-${PROJECT_ROOT}/runs/adaptive_isp_1h_20261225/full_1105/per_camera_efficiency/best_val.pt}"

WANDB_PROJECT="${WANDB_PROJECT:-cv-ad-cem-gap-diagnosis}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_GROUP="${WANDB_GROUP:-cem_gap_suite_${STAMP}}"

WANDB_ARGS=(--wandb-project "${WANDB_PROJECT}" --wandb-group "${WANDB_GROUP}")
if [[ -n "${WANDB_ENTITY}" ]]; then
  WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
fi

ARTIFACT_ARGS=()
if [[ "${UPLOAD_ARTIFACT}" == "1" ]]; then
  ARTIFACT_ARGS=(--upload-wandb-artifact)
fi

mkdir -p "${OUT_ROOT}/logs"

print_gpu_status() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader
  else
    echo "nvidia-smi not found (CPU mode)"
  fi
}

echo "============================================================================="
echo "CV-AD H100 Parallel Research Suite: In-Bank vs. E2E CEM Gap & Algorithm A Zoo"
echo "  Profile         : ${RUN_PROFILE}"
echo "  Output Root     : ${OUT_ROOT}"
echo "  Algorithm A Run : ${ALGO_A_RUN}"
echo "  W&B Project     : ${WANDB_PROJECT} (group: ${WANDB_GROUP})"
echo "  Target VRAM     : ${TARGET_VRAM_FRAC} (parallel shards/split: ${ZOO_SHARDS})"
echo "  Max Scenes      : ${MAX_SCENES} (0=all)"
echo "  Live GPU Status : $(print_gpu_status)"
echo "============================================================================="

if [[ "${RUN_PROFILE}" == "offline" ]]; then
  echo "[OFFLINE] Running zero-GPU metric correlation audit on existing Algorithm A test run..."
  "${PYTHON_BIN}" -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
    --mode algo_a \
    --split test \
    --phase offline_bank \
    --algo-a-run "${ALGO_A_RUN}" \
    --output-dir "${OUT_ROOT}/offline_algo_a_test" \
    --max-scenes "${MAX_SCENES}"
  exit 0
fi

# Start lightweight background VRAM telemetry logger (10s interval)
VRAM_LOG="${OUT_ROOT}/vram_telemetry.csv"
(
  echo "timestamp_utc,mem_used_mib,mem_free_mib,mem_total_mib,gpu_util_pct" > "${VRAM_LOG}"
  while true; do
    if command -v nvidia-smi >/dev/null 2>&1; then
      ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      line="$(nvidia-smi --query-gpu=memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
      echo "${ts},${line}" >> "${VRAM_LOG}"
    fi
    sleep 10
  done
) &
VRAM_MON_PID=$!
trap 'kill "${VRAM_MON_PID}" 2>/dev/null || true' EXIT

# -----------------------------------------------------------------------------
# STAGE 0: Train Full Algorithm A Zoo (CPU multi-core, ~1-3 min)
# -----------------------------------------------------------------------------
echo ""
echo ">>> [STAGE 0] Training full Algorithm A Zoo (LightGBM / XGBoost / CatBoost / HistGB / CEM-Safe DualHead)..."
"${PYTHON_BIN}" -u experiments/patch_actions_cv/train_algorithm_a_zoo.py \
  --algo-a-run "${ALGO_A_RUN}" \
  --output-dir "${ZOO_DIR}" \
  --n-jobs 8 \
  2>&1 | tee "${OUT_ROOT}/logs/stage0_train_zoo.log"

ZOO_MANIFEST="${ZOO_DIR}/zoo_manifest.json"

# -----------------------------------------------------------------------------
# STAGE 1: Parallel H100 GPU Inference Wave (6 Concurrent GPU Workers -> >=90% VRAM!)
# Staggered launches (6s apart) prevent simultaneous PyTorch init spikes.
# -----------------------------------------------------------------------------
echo ""
echo ">>> [STAGE 1] Launching Parallel H100 GPU Wave (respecting existing ~20GB job, saturating remaining ~60GB)..."
GPU_PIDS=()
GPU_NAMES=()

launch_gpu_job() {
  local name="$1"
  shift
  echo "  [SPAWN GPU] ${name} -> ${OUT_ROOT}/logs/${name}.log"
  "$@" > "${OUT_ROOT}/logs/${name}.log" 2>&1 &
  GPU_PIDS+=("$!")
  GPU_NAMES+=("${name}")
  sleep 6
}

# Workers 1..ZOO_SHARDS: Algorithm A Zoo x Alpha Sweep E2E on VAL (Goodhart Curve + Metric Selection)
for ((s=0; s<ZOO_SHARDS; s++)); do
  launch_gpu_job "gpu_zoo_val_s${s}" \
    "${PYTHON_BIN}" -u experiments/patch_actions_cv/run_algo_a_zoo_e2e_sweep.py \
      --split val --phase predict \
      --algo-a-run "${ALGO_A_RUN}" \
      --zoo-manifest "${ZOO_MANIFEST}" \
      --output-dir "${OUT_ROOT}/zoo_e2e_val" \
      --shard-id "${s}" --num-shards "${ZOO_SHARDS}" \
      --max-scenes "${MAX_SCENES}" \
      --target-vram-frac 0.0
done

# Workers (ZOO_SHARDS+1)..(2*ZOO_SHARDS): Algorithm A Zoo x Alpha Sweep E2E on SOURCE-TEST
for ((s=0; s<ZOO_SHARDS; s++)); do
  launch_gpu_job "gpu_zoo_test_s${s}" \
    "${PYTHON_BIN}" -u experiments/patch_actions_cv/run_algo_a_zoo_e2e_sweep.py \
      --split test --phase predict \
      --algo-a-run "${ALGO_A_RUN}" \
      --zoo-manifest "${ZOO_MANIFEST}" \
      --output-dir "${OUT_ROOT}/zoo_e2e_test" \
      --shard-id "${s}" --num-shards "${ZOO_SHARDS}" \
      --max-scenes "${MAX_SCENES}" \
      --target-vram-frac 0.0
done

# Worker 5: Stage-Swap Factorial + Iter 0..5 Goodhart Trace + Scale Calibration (Algo A val/test + AdaptiveISP)
launch_gpu_job "gpu_stage_swap_and_isp" bash -c "
  set -euo pipefail
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
    --mode algo_a --split val --phase predict \
    --algo-a-run '${ALGO_A_RUN}' --output-dir '${OUT_ROOT}/stage_swap_algo_a_val' \
    --max-scenes '${MAX_SCENES}'
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
    --mode algo_a --split test --phase predict \
    --algo-a-run '${ALGO_A_RUN}' --output-dir '${OUT_ROOT}/stage_swap_algo_a_test' \
    --max-scenes '${MAX_SCENES}'
  if [[ -f '${ISP_CKPT_GLOBAL}' ]]; then
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode adaptive_isp --split test --phase predict \
      --isp-checkpoint '${ISP_CKPT_GLOBAL}' --output-dir '${OUT_ROOT}/stage_swap_isp_global' \
      --max-scenes '${MAX_SCENES}'
  fi
  if [[ -f '${ISP_CKPT_PERCAM}' ]]; then
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode adaptive_isp --split test --phase predict \
      --isp-checkpoint '${ISP_CKPT_PERCAM}' --isp-per-camera \
      --output-dir '${OUT_ROOT}/stage_swap_isp_percam' \
      --max-scenes '${MAX_SCENES}'
  fi
"

# Worker 6: Entropy-Guided Branching Rollout & Failure-Mode Dataset Miner (val + test)
# Last worker also tops up global VRAM cleanly to TARGET_VRAM_FRAC (>=90%) safely!
launch_gpu_job "gpu_entropy_failure_miner" bash -c "
  set -euo pipefail
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/mine_entropy_failure_modes.py \
    --split val --phase mine_gpu \
    --algo-a-run '${ALGO_A_RUN}' --output-dir '${OUT_ROOT}/failure_miner_val' \
    --entropy-top-pct '${ENTROPY_TOP_PCT}' --max-branches-per-log '${MAX_BRANCHES_PER_LOG}' \
    --branch-k '${BRANCH_K}' --horizon-steps '${HORIZON_STEPS}' \
    --max-scenes '${MAX_SCENES}' --target-vram-frac '${TARGET_VRAM_FRAC}'
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/mine_entropy_failure_modes.py \
    --split test --phase mine_gpu \
    --algo-a-run '${ALGO_A_RUN}' --output-dir '${OUT_ROOT}/failure_miner_test' \
    --entropy-top-pct '${ENTROPY_TOP_PCT}' --max-branches-per-log '${MAX_BRANCHES_PER_LOG}' \
    --branch-k '${BRANCH_K}' --horizon-steps '${HORIZON_STEPS}' \
    --max-scenes '${MAX_SCENES}' --target-vram-frac '${TARGET_VRAM_FRAC}'
"

# Optional Worker 7: Retrain Joint-E2E AdaptiveISP & DrivoR-Reaction Visual Rerankers
if [[ "${RUN_VISUAL_RETRAIN}" == "1" ]]; then
  launch_gpu_job "gpu_visual_edit_e2e_retrain" bash -c "
    set -euo pipefail
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/train_drivor_reranker_e2e_gpu.py \
      --models hgb lgbm catboost --output-dir '${OUT_ROOT}/visual_reaction_rerankers' \
      --wandb-project '${WANDB_PROJECT}' --wandb-group '${WANDB_GROUP}'
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/train_adaptive_isp_drivor_gpu.py \
      --mode online_drivor --epochs 12 --select-by joint_e2e \
      --regret-weight 1.0 --invalid-weight 2.0 \
      --output-dir '${OUT_ROOT}/adaptive_isp_joint_e2e' \
      --wandb-project '${WANDB_PROJECT}' --wandb-group '${WANDB_GROUP}'
  "
fi

echo "  [GPU WAVE] All ${#GPU_PIDS[@]} GPU workers launched. Live GPU status:"
echo "  $(print_gpu_status)"

FAILED_GPU=0
for i in "${!GPU_PIDS[@]}"; do
  if wait "${GPU_PIDS[$i]}"; then
    echo "  [DONE GPU] ${GPU_NAMES[$i]}"
  else
    echo "  [FAIL GPU] ${GPU_NAMES[$i]} (check ${OUT_ROOT}/logs/${GPU_NAMES[$i]}.log)" >&2
    FAILED_GPU=1
  fi
done
if [[ "${FAILED_GPU}" != "0" ]]; then
  echo "[ERROR] One or more GPU workers failed; aborting before oracle stage." >&2
  exit 1
fi

# -----------------------------------------------------------------------------
# STAGE 2: Parallel Multi-Process Official NAVSIM PDMS Oracle + Analysis + W&B
# -----------------------------------------------------------------------------
echo ""
echo ">>> [STAGE 2] Running Official NAVSIM PDMS Oracle + Causal Analysis + W&B Logging..."

CPU_PIDS=()
CPU_NAMES=()
launch_cpu_job() {
  local name="$1"
  shift
  echo "  [SPAWN ORACLE+ANALYZE] ${name} -> ${OUT_ROOT}/logs/${name}.log"
  "$@" > "${OUT_ROOT}/logs/${name}.log" 2>&1 &
  CPU_PIDS+=("$!")
  CPU_NAMES+=("${name}")
}

# 1. Zoo E2E Val (Oracle -> Analyze + Goodhart Curves + Cross-Model Metric Alignment -> W&B)
launch_cpu_job "oracle_analyze_zoo_val" bash -c "
  set -euo pipefail
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/run_algo_a_zoo_e2e_sweep.py \
    --split val --phase oracle --algo-a-run '${ALGO_A_RUN}' --zoo-manifest '${ZOO_MANIFEST}' \
    --output-dir '${OUT_ROOT}/zoo_e2e_val' --max-scenes '${MAX_SCENES}' --oracle-workers '${ORACLE_WORKERS}'
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/run_algo_a_zoo_e2e_sweep.py \
    --split val --phase analyze --algo-a-run '${ALGO_A_RUN}' --zoo-manifest '${ZOO_MANIFEST}' \
    --output-dir '${OUT_ROOT}/zoo_e2e_val' --max-scenes '${MAX_SCENES}' \
    --wandb-run-name 'zoo_e2e_sweep_val' ${WANDB_ARGS[*]}
"

# 2. Zoo E2E Test (Oracle -> Analyze + Goodhart Curves + Cross-Model Metric Alignment -> W&B)
launch_cpu_job "oracle_analyze_zoo_test" bash -c "
  set -euo pipefail
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/run_algo_a_zoo_e2e_sweep.py \
    --split test --phase oracle --algo-a-run '${ALGO_A_RUN}' --zoo-manifest '${ZOO_MANIFEST}' \
    --output-dir '${OUT_ROOT}/zoo_e2e_test' --max-scenes '${MAX_SCENES}' --oracle-workers '${ORACLE_WORKERS}'
  '${PYTHON_BIN}' -u experiments/patch_actions_cv/run_algo_a_zoo_e2e_sweep.py \
    --split test --phase analyze --algo-a-run '${ALGO_A_RUN}' --zoo-manifest '${ZOO_MANIFEST}' \
    --output-dir '${OUT_ROOT}/zoo_e2e_test' --max-scenes '${MAX_SCENES}' \
    --wandb-run-name 'zoo_e2e_sweep_test' ${WANDB_ARGS[*]}
"

# 3. Stage-Swap Factorial + Iter 0..5 Goodhart Trace (Algo A + AdaptiveISP)
launch_cpu_job "oracle_analyze_stage_swap" bash -c "
  set -euo pipefail
  for sp in val test; do
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode algo_a --split \"\${sp}\" --phase oracle --algo-a-run '${ALGO_A_RUN}' \
      --output-dir '${OUT_ROOT}/stage_swap_algo_a_'\${sp} --max-scenes '${MAX_SCENES}' --oracle-workers 2
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode algo_a --split \"\${sp}\" --phase analyze --algo-a-run '${ALGO_A_RUN}' \
      --output-dir '${OUT_ROOT}/stage_swap_algo_a_'\${sp} --max-scenes '${MAX_SCENES}' \
      --wandb-run-name \"stage_swap_algo_a_\${sp}\" ${WANDB_ARGS[*]}
  done
  if [[ -d '${OUT_ROOT}/stage_swap_isp_global/predictions' ]]; then
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode adaptive_isp --split test --phase oracle --isp-checkpoint '${ISP_CKPT_GLOBAL}' \
      --output-dir '${OUT_ROOT}/stage_swap_isp_global' --max-scenes '${MAX_SCENES}' --oracle-workers 2
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode adaptive_isp --split test --phase analyze --isp-checkpoint '${ISP_CKPT_GLOBAL}' \
      --output-dir '${OUT_ROOT}/stage_swap_isp_global' --max-scenes '${MAX_SCENES}' \
      --wandb-run-name 'stage_swap_isp_global' ${WANDB_ARGS[*]}
  fi
  if [[ -d '${OUT_ROOT}/stage_swap_isp_percam/predictions' ]]; then
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode adaptive_isp --split test --phase oracle --isp-checkpoint '${ISP_CKPT_PERCAM}' --isp-per-camera \
      --output-dir '${OUT_ROOT}/stage_swap_isp_percam' --max-scenes '${MAX_SCENES}' --oracle-workers 2
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/diagnose_bank_vs_cem_gap.py \
      --mode adaptive_isp --split test --phase analyze --isp-checkpoint '${ISP_CKPT_PERCAM}' --isp-per-camera \
      --output-dir '${OUT_ROOT}/stage_swap_isp_percam' --max-scenes '${MAX_SCENES}' \
      --wandb-run-name 'stage_swap_isp_percam' ${WANDB_ARGS[*]}
  fi
"

# 4. Entropy-Guided Branching Rollout -> Long-Term Metrics + Failure-Mode Dataset + W&B Artifact
launch_cpu_job "oracle_analyze_failure_miner" bash -c "
  set -euo pipefail
  for sp in val test; do
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/mine_entropy_failure_modes.py \
      --split \"\${sp}\" --phase oracle --algo-a-run '${ALGO_A_RUN}' \
      --output-dir '${OUT_ROOT}/failure_miner_'\${sp} --oracle-workers 2
    '${PYTHON_BIN}' -u experiments/patch_actions_cv/mine_entropy_failure_modes.py \
      --split \"\${sp}\" --phase build_dataset --algo-a-run '${ALGO_A_RUN}' \
      --output-dir '${OUT_ROOT}/failure_miner_'\${sp} \
      --entropy-top-pct '${ENTROPY_TOP_PCT}' --max-branches-per-log '${MAX_BRANCHES_PER_LOG}' \
      --branch-k '${BRANCH_K}' --horizon-steps '${HORIZON_STEPS}' \
      --wandb-run-name \"entropy_failure_miner_\${sp}\" ${WANDB_ARGS[*]} ${ARTIFACT_ARGS[*]}
  done
"

FAILED_CPU=0
for i in "${!CPU_PIDS[@]}"; do
  if wait "${CPU_PIDS[$i]}"; then
    echo "  [DONE ORACLE+ANALYZE] ${CPU_NAMES[$i]}"
  else
    echo "  [FAIL ORACLE+ANALYZE] ${CPU_NAMES[$i]} (check ${OUT_ROOT}/logs/${CPU_NAMES[$i]}.log)" >&2
    FAILED_CPU=1
  fi
done

# Write unified Master Index pointing to every report & dataset
cat > "${OUT_ROOT}/MASTER_INDEX.md" <<EOF
# CV-AD In-Bank vs. E2E CEM Gap & Algorithm A Zoo — Master Run Index

- **W&B Project / Group:** \`${WANDB_PROJECT}\` / \`${WANDB_GROUP}\`
- **VRAM Telemetry:** \`${VRAM_LOG}\`

## Generated Reports & Artifacts

1. **Pillar 1 & 4 — Algorithm A Zoo × Alpha-Sweep E2E Leaderboard & Goodhart Curves:**
   - Val: \`${OUT_ROOT}/zoo_e2e_val/ZOO_E2E_REPORT.md\` (\`zoo_e2e_summary.json\`)
   - Source-Test: \`${OUT_ROOT}/zoo_e2e_test/ZOO_E2E_REPORT.md\` (\`zoo_e2e_summary.json\`)
2. **Pillar 2 — Stage-Swap Factorial, Iter 0..5 Goodhart Trace, & Per-Scene Metric Correlation:**
   - Algorithm A (Val): \`${OUT_ROOT}/stage_swap_algo_a_val/CEM_GAP_DIAGNOSIS.md\`
   - Algorithm A (Test): \`${OUT_ROOT}/stage_swap_algo_a_test/CEM_GAP_DIAGNOSIS.md\`
   - AdaptiveISP Global: \`${OUT_ROOT}/stage_swap_isp_global/CEM_GAP_DIAGNOSIS.md\`
   - AdaptiveISP Per-Camera: \`${OUT_ROOT}/stage_swap_isp_percam/CEM_GAP_DIAGNOSIS.md\`
3. **Pillar 3 — Entropy-Guided Branching Rollout, Long-Term Metrics, & Failure-Mode Dataset:**
   - Val: \`${OUT_ROOT}/failure_miner_val/FAILURE_MODES_REPORT.md\` + \`failure_mode_dataset/manifest.jsonl\`
   - Test: \`${OUT_ROOT}/failure_miner_test/FAILURE_MODES_REPORT.md\` + \`failure_mode_dataset/manifest.jsonl\`
EOF

echo "============================================================================="
echo "ALL STAGES FINISHED (CPU status=${FAILED_CPU})!"
echo "Master Index: ${OUT_ROOT}/MASTER_INDEX.md"
echo "============================================================================="
exit "${FAILED_CPU}"
