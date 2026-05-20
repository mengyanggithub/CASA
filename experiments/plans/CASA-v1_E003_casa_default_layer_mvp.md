# CASA-v1_E003：CASA-default layer MVP

## 状态

```text
planned
```

## 前置条件

优先完成：

```text
CASA-v1_E000
CASA-v1_E001
CASA-v1_E002
```

如果 E002 无法证明 minimal projection 的符号和 `drift_pred_after` 自洽，不进入 E003。

## Hypothesis

CASA-default layer 使用 Huberized K3、sqrt-Fisher-derived diagonal metric、risk-adaptive alignment budget 和 post-optimizer CASA-layer 后，相对 minimal / baseline 改善 stability-performance trade-off，且 throughput regression 可接受。

## 需要代码改动

预计需要：

```text
CCL-003
```

## 实现范围

Paper/default 实现：

- Huberized K3 drift；
- sqrt-Fisher-derived diagonal metric；
- risk-adaptive alignment budget；
- post-optimizer CASA-layer；
- strict denominator branch。

`Omega_B` 和 `log1p` 可以记录 / 初步使用，但必须标成 risk modifier / enhanced controller，并放入 E004 ablation 计划。

不做：

- CASA-k；
- multi-version active-set projection；
- 完整 tau sweep；
- 大规模泛化实验。

## 推荐默认超参

```yaml
use_casa: true
casa_mode: layer
casa_drift: huberized_k3
casa_metric: sqrt_fisher_derived
casa_metric_source: score_grad_second_moment
casa_fisher_ema_decay: 0.95
casa_budget: risk_adaptive_alignment
casa_risk_transform: log1p
casa_use_omega: true
casa_projection_freq: 1
casa_drift_grad_freq: 1
casa_drift_clip: 5.0
casa_seq_clip: 2.0
casa_alignment_cap_base: 0.10
casa_alignment_cap_lambda: 0.20
casa_multi_version_topk: 1
casa_denominator_eps: 1e-12
casa_metric_eps: 1e-8
casa_layer_budget: local_first_then_global_allocated
casa_strict_projection_branch: true
```

## 必需日志字段

```text
casa/drift_norm
casa/update_norm
casa/alignment
casa/alignment_cap
casa/projection_alpha
casa/projection_rate
casa/projection_strength
casa/drift_pred_before
casa/drift_pred_after
casa/risk_log1p
casa/metric_mean
casa/metric_max
casa/omega
casa/huber_k3_drift
casa/drift_clip_pos_rate
casa/drift_clip_neg_rate
casa/ratio_mean
casa/ratio_max
casa/denominator_H
casa/denominator_skip_rate
casa/layer_budget_sum
casa/global_budget
```

## 对比对象

最低要求：

1. E000 stale baseline；
2. E002 CASA-minimal；
3. E003 CASA-default layer。

理想扩展：

- scalar KL penalty；
- scalar gradient damping；
- rollout correction baseline；
- GAC-style baseline。

## 成功标准

至少需要：

- 相对 E000 / E002，KL spike count 下降；
- seed variance 下降或不恶化；
- `drift_pred_after` 和 budget logs 自洽；
- main eval 指标不显著下降；
- throughput / wall-clock regression 可接受；
- layer local budget coverage 可解释；
- `Omega_B` / `log1p` 若启用，必须能在 E004 中 ablate。

## Stop condition

如果 metric source 不清楚、layer coverage 不完整、risk modifier 被误用成 drift direction，或 projection 日志缺失，则标记为 `invalid_result` 或 `needs_code_change`。
