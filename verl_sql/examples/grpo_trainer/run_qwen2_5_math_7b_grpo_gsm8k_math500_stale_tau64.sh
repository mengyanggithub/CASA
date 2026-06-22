#!/usr/bin/env bash
set -x

# GRPO + stale experiment: tau=64.

TAU=64

MODEL_PATH=${MODEL_PATH:-/mnt/bn/sophon-exp-hl/exp/yangmeng/models/Qwen2.5-Math-7B}
DATA_DIR=${DATA_DIR:-/mnt/bn/sophon-exp-hl/exp/yangmeng/data}

train_files="['${DATA_DIR}/gsm8k/train.parquet']"
val_files="['${DATA_DIR}/math500/test.parquet']"

n_resp_per_prompt=${N_RESP_PER_PROMPT:-8}
temperature=${TEMPERATURE:-1.0}
top_p=${TOP_P:-1.0}
top_k=${TOP_K:--1}
rollout_mode=${ROLLOUT_MODE:-async}
calculate_log_probs=${CALCULATE_LOG_PROBS:-True}

max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}

n_gpus=${N_GPUS:-8}
lr=${LR:-5e-7}
train_batch_size=${TRAIN_BATCH_SIZE:-1024}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-256}
ppo_micro_batch_size=${PPO_MICRO_BATCH_SIZE:-16}
use_casa=${USE_CASA:-false}
casa_mode=${CASA_MODE:-minimal}
use_casa_diagnostics=${USE_CASA_DIAGNOSTICS:-false}
casa_drift=${CASA_DRIFT:-huberized_k3}
casa_apply_projection=${CASA_APPLY_PROJECTION:-false}
casa_drift_clip=${CASA_DRIFT_CLIP:-5.0}
casa_projection_geometry=${CASA_PROJECTION_GEOMETRY:-euclidean}
casa_budget=${CASA_BUDGET:-0.0}
casa_denominator_eps=${CASA_DENOMINATOR_EPS:-1e-12}
casa_strict_projection_branch=${CASA_STRICT_PROJECTION_BRANCH:-true}

total_epochs=${TOTAL_EPOCHS:-40}
test_freq=${TEST_FREQ:-5}
save_freq=${SAVE_FREQ:-10}

project_name=${PROJECT_NAME:-verl_grpo_casa_gsm8k_math500}
exp_name=${EXP_NAME:-qwen2_5_math_7b_stale_tau${TAU}}
ckpts_dir=${CKPTS_DIR:-checkpoints/${project_name}/${exp_name}}

LOGGER=${LOGGER:-'["console","wandb"]'}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.truncation='left' \
    +data.stale_iteration=${TAU} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_casa=${use_casa} \
    actor_rollout_ref.actor.casa_mode=${casa_mode} \
    actor_rollout_ref.actor.use_casa_diagnostics=${use_casa_diagnostics} \
    actor_rollout_ref.actor.casa_drift=${casa_drift} \
    actor_rollout_ref.actor.casa_apply_projection=${casa_apply_projection} \
    actor_rollout_ref.actor.casa_drift_clip=${casa_drift_clip} \
    actor_rollout_ref.actor.casa_projection_geometry=${casa_projection_geometry} \
    actor_rollout_ref.actor.casa_budget=${casa_budget} \
    actor_rollout_ref.actor.casa_denominator_eps=${casa_denominator_eps} \
    actor_rollout_ref.actor.casa_strict_projection_branch=${casa_strict_projection_branch} \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${ppo_micro_batch_size} \
    actor_rollout_ref.rollout.calculate_log_probs=${calculate_log_probs} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${ppo_micro_batch_size} \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=dapo \
    trainer.critic_warmup=0 \
    trainer.logger="${LOGGER}" \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${exp_name} \
    trainer.default_local_dir=${ckpts_dir} \
    trainer.n_gpus_per_node=${n_gpus} \
    trainer.nnodes=1 \
    trainer.save_freq=${save_freq} \
    trainer.test_freq=${test_freq} \
    trainer.total_epochs=${total_epochs} \
    "$@"
