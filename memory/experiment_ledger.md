# CASA 实验主账本

本文件只记录 revised-final 初始化后的 active 实验迭代。旧实验总结放在 `memory/legacy_casa_summary.md`。

## 当前目标

验证 `CASA-v1`：控制 proposed actor update 是否在 fixed stale batch 上继续放大 behavior-current drift，从而提升异步 / stale LLM RL 的稳定性。

## 当前 active family

```text
CASA-v1
```

## 当前 best run

尚无。等待 baseline 和首轮手动实验结果。

---

## 迭代 000：baseline reconstruction / baseline anchoring

### 实验 ID

```text
CASA-v1_E000
```

### Hypothesis

在实现 CASA projection 前，必须先固定 stale baseline、配置、commit、数据/eval 口径和核心稳定性指标；否则后续 CASA-minimal / default 的好坏无法归因。

### Plan

```text
experiments/plans/CASA-v1_E000_baseline_reconstruction.md
```

### 状态

```text
planned
```

### Required Code Change

无。除非当前 baseline 无法记录最基本的 KL / accuracy / throughput 指标。

### Manual Run

等待用户手动运行或补充已有 baseline 结果。

### Result / Analysis / Decision

尚无。

---

## 迭代 001：staleness alignment diagnostic, no projection

### 实验 ID

```text
CASA-v1_E001
```

### Hypothesis

即使不启用 CASA projection，仅记录 `m_B(u_0)=d_B^{*T}u_0`、alignment、Huberized K3 drift、ratio tail、KL spike 和 validation dip，也可以检验 stale drift alignment 是否具有解释力。

### Plan

```text
experiments/plans/CASA-v1_E001_staleness_alignment_diagnostic.md
```

### 状态

```text
planned
```

### Required Code Change

预计需要 `CCL-001`：只增加诊断日志，尽量不改变训练行为。

### Decision

等待 E000 baseline 固定后执行。

---

## 迭代 002：CASA-minimal projection smoke

### 实验 ID

```text
CASA-v1_E002
```

### Hypothesis

Huberized K3 drift + post-optimizer proposed delta + Euclidean/simple diagonal half-space projection + fixed 或 zero budget 能验证 projection 机制本身是否自洽，并让 `drift_pred_after <= b_B` 或显著低于 before。

### Plan

```text
experiments/plans/CASA-v1_E002_casa_minimal_projection.md
```

### 状态

```text
planned
```

### Required Code Change

预计需要 `CCL-002`：实现 CASA-minimal projection、strict denominator branch 和基础 projection logs。

### Decision

E001 若显示 alignment 完全无法解释 KL spike / validation dip，则暂停 E002 或将其降级为探索性实验。

---

## 迭代 003：CASA-default layer MVP

### 实验 ID

```text
CASA-v1_E003
```

### Hypothesis

CASA-default layer 使用 Huberized K3、sqrt-Fisher-derived diagonal metric、risk-adaptive alignment budget 和 post-optimizer CASA-layer 后，相对 minimal / baseline 改善 stability-performance trade-off，且 throughput regression 可接受。

### Plan

```text
experiments/plans/CASA-v1_E003_casa_default_layer_mvp.md
```

### 状态

```text
planned
```

### Required Code Change

预计需要 `CCL-003`：实现 CASA-default layer 和完整诊断日志。

### Decision

E002 若 projection 符号、strict branch 或 drift_pred_after 不能自洽，则不进入 E003。

---

## Deferred：enhanced / system backlog

```text
CASA-v1_E004 = enhanced risk controller ablation
CASA-v1_E005 = system extensions / appendix
```

E004/E005 当前状态为 `deferred`。它们不应排在 E000/E001/E002/E003 前。
