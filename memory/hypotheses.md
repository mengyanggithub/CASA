# CASA Hypotheses / 假设池

## H001：stale drift amplification 是异步 LLM RL 的核心不稳定机制之一

```text
status: active
linked_experiments: [CASA-v1_E001]
priority: high
```

如果 `m_B(u_0)=d_B^{*T}u_0` 或 normalized alignment 能解释 KL spike、ratio tail 或 validation dip，则 CASA 的问题定义成立。

## H002：只做 sample-level correction 不足以完全控制 update-level drift

```text
status: open
linked_experiments: []
priority: medium
```

如果 rollout correction 后仍存在 alignment-driven instability，则 CASA 可以作为 update-level complement。

## H003：CASA-minimal 能验证 projection 机制本身

```text
status: active
linked_experiments: [CASA-v1_E002]
priority: high
```

Huberized K3 drift + post-optimizer proposed delta + half-space projection 应让 `drift_pred_after <= b_B` 或显著低于 before，并提供最小机制证据。

## H004：CASA-default layer 足以作为 practical paper implementation

```text
status: active
linked_experiments: [CASA-v1_E003]
priority: high
```

sqrt-Fisher-derived diagonal metric、risk-adaptive alignment budget 和 layer-wise post-optimizer projection 应相对 minimal / baseline 改善 stability-performance trade-off。

## H005：risk-adaptive budget 优于硬约束 `d_B^{*T}u <= 0`

```text
status: open
linked_experiments: [CASA-v1_E004]
priority: medium
```

允许低风险 batch 有少量正 alignment，避免过度保守。`Omega_B` 和 `log1p` 只作为 risk modifier / budget controller。

## H006：CASA-k / multi-version 是后续 system extension

```text
status: deferred
linked_experiments: [CASA-v1_E005]
priority: low_initially
```

先验证 single / top-1 behavior version，避免实现复杂度掩盖核心 signal。CASA-k 是 amortized / approximate control，不继承 exact per-step fixed-batch guarantee。
