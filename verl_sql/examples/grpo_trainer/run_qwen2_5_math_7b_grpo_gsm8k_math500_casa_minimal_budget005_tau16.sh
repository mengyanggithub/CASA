#!/usr/bin/env bash
set -euo pipefail

# CASA-v1_E002_R004 ablation: CASA-minimal projection, tau=16, fixed budget 0.05.
# This tests whether zero-budget projection was too conservative in E002_R002.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export USE_CASA="${USE_CASA:-true}"
export CASA_MODE="${CASA_MODE:-minimal}"
export USE_CASA_DIAGNOSTICS="${USE_CASA_DIAGNOSTICS:-false}"
export CASA_DRIFT="${CASA_DRIFT:-huberized_k3}"
export CASA_APPLY_PROJECTION="${CASA_APPLY_PROJECTION:-true}"
export CASA_DRIFT_CLIP="${CASA_DRIFT_CLIP:-5.0}"
export CASA_PROJECTION_GEOMETRY="${CASA_PROJECTION_GEOMETRY:-euclidean}"
export CASA_BUDGET="${CASA_BUDGET:-0.05}"
export CASA_DENOMINATOR_EPS="${CASA_DENOMINATOR_EPS:-1e-12}"
export CASA_STRICT_PROJECTION_BRANCH="${CASA_STRICT_PROJECTION_BRANCH:-true}"
export CALCULATE_LOG_PROBS="${CALCULATE_LOG_PROBS:-True}"

export PROJECT_NAME="${PROJECT_NAME:-verl_grpo_casa_gsm8k_math500}"
export EXP_NAME="${EXP_NAME:-CASA-v1_E002_R004_qwen2_5_math_7b_casa_minimal_budget005_tau16}"

exec "${SCRIPT_DIR}/run_qwen2_5_math_7b_grpo_gsm8k_math500_casa_minimal_tau16.sh" "$@"
