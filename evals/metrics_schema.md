# CASA Metrics Schema

本文件定义用户手动上传 run 结果时，Codex 分析所需的字段。

## 1. Run identity

```yaml
run_id: <RUN_ID>
family_id: CASA-v1
experiment_id: CASA-v1_E000
branch: null
commit: null
config_path: null
launch_script: null
config_hash: null
seed: null
parent_run: null
```

## 2. Setting

```yaml
model: null
train_dataset: null
eval_dataset: null
rl_algorithm: null
staleness_tau: null
rollout_correction: null
prompt_template_version: null
reward_function_version: null
behavior_logprob_available: null
```

## 3. Main performance metrics

```yaml
best_validation_accuracy: null
last_validation_accuracy: null
mean_last_accuracy_over_seeds: null
reward_mean: null
reward_std: null
```

## 4. Stability metrics

```yaml
actor_kl_mean: null
actor_kl_max: null
kl_spike_count: null
importance_ratio_tail: null
validation_dip_after_spike: null
seed_variance: null
training_collapse_step: null
```

## 5. CASA canonical diagnostic metrics

```yaml
casa/drift_norm: null
casa/update_norm: null
casa/alignment: null
casa/alignment_cap: null
casa/projection_alpha: null
casa/projection_rate: null
casa/projection_strength: null
casa/drift_pred_before: null
casa/drift_pred_after: null
casa/risk_log1p: null
casa/metric_mean: null
casa/metric_max: null
casa/omega: null
casa/huber_k3_drift: null
casa/drift_clip_pos_rate: null
casa/drift_clip_neg_rate: null
casa/ratio_mean: null
casa/ratio_max: null
casa/denominator_H: null
casa/denominator_skip_rate: null
casa/layer_budget_sum: null
casa/global_budget: null
```

对于 `CASA-v1_E000`，CASA diagnostic metrics 可以为空。对于 E001，projection metrics 可以为空，但 alignment / Huberized K3 / ratio fields 应尽量完整。对于 E002/E003，projection 和 denominator fields 缺失会降低结论可信度。

## 6. Legacy aliases

以下字段只用于兼容旧日志，不是 canonical required fields：

```yaml
legacy_aliases:
  casa/k3_drift: casa/huber_k3_drift
  casa/fisher_metric_mean: casa/metric_mean
  casa/fisher_metric_max: casa/metric_max
```

分析时如果只看到 legacy alias，应在 run analysis 中说明字段来自旧命名。

## 7. Cost metrics

```yaml
throughput_tokens_per_second: null
wall_clock_time: null
gpu_hours: null
max_memory_allocated: null
extra_backward_count: null
```

## 8. Artifact pointers

```yaml
metrics_file: null
config_file: null
launch_script: null
log_file: null
checkpoint_path: null
wandb_url: null
tensorboard_url: null
notes_file: null
```
