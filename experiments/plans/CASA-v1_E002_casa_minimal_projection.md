# CASA-v1_E002：CASA-minimal projection smoke / proof-of-concept

## 状态

```text
planned
```

## 前置条件

优先完成：

```text
CASA-v1_E000
CASA-v1_E001
```

如果 E001 显示 alignment 完全无法解释不稳定性，不建议直接实现 E002。

## Hypothesis

CASA-minimal projection 能让 `drift_pred_after <= b_B` 或显著低于 `drift_pred_before`，并降低 spike 风险。E002 只验证 projection 机制本身，不证明所有 paper claim。

## 需要代码改动

预计需要：

```text
CCL-002
```

## 实现范围

最小可运行 CASA：

- Huberized K3 drift；
- post-optimizer proposed delta `u_0`；
- Euclidean 或 simple diagonal projection；
- fixed budget 或 `b=0`；
- strict denominator branch；
- basic projection logs。

不做：

- sqrt-Fisher-derived metric；
- adaptive budget；
- `Omega_B`；
- CASA-k；
- multi-version；
- active-set QP；
- full tau sweep。

## 推荐默认超参

```yaml
use_casa: true
casa_mode: minimal
casa_drift: huberized_k3
casa_projection_geometry: euclidean
casa_budget: fixed_or_zero
casa_projection_freq: 1
casa_drift_grad_freq: 1
casa_drift_clip: 5.0
casa_denominator_eps: 1e-12
casa_strict_projection_branch: true
casa_use_omega: false
casa_risk_transform: none
casa_multi_version_topk: 1
```

## Strict branch invariant

```text
if d_B^{*T} u_0 <= b_B:
    alpha = 0
elif H_B > eps_H:
    alpha = (d_B^{*T} u_0 - b_B) / H_B
else:
    alpha = 0
    log denominator_skip
```

其中：

```text
H_B = d_B^{*T} M^{-1} d_B^*
```

## 必需日志字段

```text
casa/drift_norm
casa/update_norm
casa/alignment
casa/projection_alpha
casa/projection_rate
casa/projection_strength
casa/drift_pred_before
casa/drift_pred_after
casa/huber_k3_drift
casa/ratio_mean
casa/ratio_max
casa/denominator_H
casa/denominator_skip_rate
```

## 对比对象

最低要求：

1. E000 stale baseline；
2. E001 diagnostic-only run；
3. CASA-minimal projection smoke。

## 成功标准

不能只看单个 accuracy 提升。至少需要：

- projection step 上 `drift_pred_after <= b_B` 或显著低于 `drift_pred_before`；
- strict branch 和 denominator logs 自洽；
- KL spike risk 下降或不恶化；
- main eval 指标不显著下降；
- throughput / wall-clock regression 可接受；
- 没有违反 `memory/code_invariants.md`。

## Stop condition

如果 projection 日志缺失、符号无法验证、strict branch 缺失、或 projection 后 `drift_pred_after` 不降反升，则标记为 `invalid_result` 或 `needs_code_change`，不要继续进入 E003。
