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

## 代码库入口地图：E000-E003 递进实现准备

### 日期

```text
2026-05-21
```

### 产物

```text
docs/CODEBASE_ENTRYPOINTS.md
```

### 范围

本轮只做 codebase map；未修改训练代码，未运行训练，未更新 `memory/code_change_log.md`、`code_reviews/`、`results/` 或 `analysis/`。

### 关键发现

- 当前 `verl_sql/` 未发现 `stale_iteration`、`stale_data_queue`、`staledata`、`convert_keys_to_int32` 或 `convert_keys_to_int64` 实现。
- `references/E000_stale_impl.md` 应视为 E000 下一轮代码 patch recipe，而不是当前已存在的训练代码。
- E000 若要形成 tau=64 stale baseline，需要先实现 stale queue，除非用户提供已有可追踪 stale baseline artifact。
- E001/E002 的 canonical behavior log-prob 应来自 `rollout_log_probs`；E000 stale run 需要确认 `actor_rollout_ref.rollout.calculate_log_probs=True` 或提供等价 behavior-logprob 来源。

### 状态影响

```text
CASA-v1_E000 remains planned.
next_experiment remains CASA-v1_E000.
```

Prompt 1 实现 E000 前的主要 blocker 是：训练代码修改前需要新增或确认 E000 对应 CCL 和 patch review；本轮按用户要求未创建 CCL。

---

## 代码改动 CCL-000：E000 stale rollout queue implementation

### 日期

```text
2026-05-21
```

### 绑定实验

```text
CASA-v1_E000
```

### 状态

```text
code_changed_waiting_review
```

### 产物

```text
memory/code_change_log.md
code_reviews/codex_patch_reviews/CCL-000.md
```

### 摘要

按 `references/E000_stale_impl.md` 实现 E000 stale rollout FIFO 队列、队列 checkpoint save/load、tau0/tau64/tau128 launch 脚本和最小 smoke test。该改动只用于构造 stale baseline；未实现 E001 diagnostic、CASA projection、Huberized K3 或 E002/E003。

### 状态影响

```text
CASA-v1_E000 -> waiting_for_manual_run after CCL-000 review pass
next_experiment advanced to CASA-v1_E001 for diagnostic code implementation
```

等待后续手动运行 stale baseline；本轮未启动训练。

---

## 代码改动 CCL-001：E001 Huberized K3 diagnostic logging

### 日期

```text
2026-05-21
```

### 绑定实验

```text
CASA-v1_E001
```

### 状态

```text
code_changed_waiting_review
```

### 产物

```text
memory/code_change_log.md
code_reviews/codex_patch_reviews/CCL-001.md
```

### 摘要

实现 diagnostic-only Huberized K3 logging：默认 `use_casa_diagnostics=false`，`casa_drift=huberized_k3`，`casa_apply_projection=false`。开启诊断时，FSDP actor 使用 rollout-time `rollout_log_probs` 作为 behavior log-prob、当前 forward `log_prob` 作为 current log-prob，并通过额外 `torch.autograd.grad` 记录 drift / ratio / alignment metrics。该诊断不改变 actor loss、reward、advantage、eval 或 optimizer step。

### 状态影响

```text
CASA-v1_E001 -> code_changed_waiting_review
next_experiment remains CASA-v1_E001
```

等待人工审查 CCL-001 patch；本轮未启动训练。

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
waiting_for_manual_run
```

### Required Code Change

`CCL-000` 已实现 stale queue 基础机制，patch review 已 pass，等待人工手动运行。

### Manual Run

等待用户审查后手动运行 E000 stale baseline。优先 tau=64；运行时必须保留 behavior log-prob 来源，即 `actor_rollout_ref.rollout.calculate_log_probs=True`。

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
code_changed_waiting_review
```

### Required Code Change

`CCL-001` 已实现 Huberized K3 diagnostic logging，等待代码审查。默认关闭；开启时只记录日志，不启用 projection。

### Decision

等待 CCL-001 patch 审查和 E000/E001 手动 run 结果。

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
