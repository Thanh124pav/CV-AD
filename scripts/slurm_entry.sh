#!/bin/bash
set -euo pipefail
cd /mnt/data/thanhpv/CV-AD
source scripts/env.sh
export CV_DEADLINE=$(date -u -d '2026-12-09 13:05:00' +%s)
exec "$PY" -u experiments/core/durable_master.py
