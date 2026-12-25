#!/bin/bash
set -euo pipefail
cd /mnt/data/thanhpv/CV-AD
source scripts/env.sh
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'An allocated Slurm GPU job is required.' >&2
    exit 1
fi
exec "$PY" -u experiments/patch_actions_cv/run_isp_budget.py "$@"
