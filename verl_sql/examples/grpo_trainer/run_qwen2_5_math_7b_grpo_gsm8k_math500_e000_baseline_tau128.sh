#!/usr/bin/env bash
set -euo pipefail

# E000 revalidation baseline: tau=128, no CASA diagnostics, no projection.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH=/mnt/bn/sophon-exp-hl/exp/yangmeng/models/Qwen2.5-Math-7B
export DATA_DIR=/mnt/bn/sophon-exp-hl/exp/yangmeng/data
export N_RESP_PER_PROMPT=8
export TEMPERATURE=1.0
export TOP_P=1.0
export TOP_K=-1
export ROLLOUT_MODE=async
export MAX_PROMPT_LENGTH=1024
export MAX_RESPONSE_LENGTH=2048
export N_GPUS=8
export LR=5e-7
export TRAIN_BATCH_SIZE=1024
export PPO_MINI_BATCH_SIZE=256
export PPO_MICRO_BATCH_SIZE=16
export USE_CASA=false
export USE_CASA_DIAGNOSTICS=false
export CASA_APPLY_PROJECTION=false
export CALCULATE_LOG_PROBS=True
export TOTAL_EPOCHS=40
export TEST_FREQ=5
export SAVE_FREQ=10

export PROJECT_NAME=verl_grpo_casa_gsm8k_math500
export EXP_NAME=CASA-v1_E000_qwen2_5_math_7b_baseline_tau128
export CKPTS_DIR=checkpoints/${PROJECT_NAME}/${EXP_NAME}
export LOGGER='["console","wandb"]'

exec "${SCRIPT_DIR}/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau128.sh" "$@"
