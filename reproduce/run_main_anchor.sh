#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

: "${BEAMGUARD_RESULTS_ROOT:=results}"

source .venv/bin/activate

PYTHONPATH=. python -m scripts.run_suite   --cfg configs/s32s33_t7_main_auto.yaml   --protocols joint_day_night   --modality_sets image+radar+lidar+gps+power   --power_budgets 64   --risk_budgets 0.10   --seeds 7   --suite_out "${BEAMGUARD_RESULTS_ROOT}/joint_day_night_anchor_seed7"
