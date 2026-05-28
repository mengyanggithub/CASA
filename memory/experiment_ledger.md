# CASA 实验主账本

本文件只记录 revised-final 初始化后的 active 实验迭代。旧实验总结放在 `memory/legacy_casa_summary.md`。

## 当前目标

验证 `CASA-v1`：控制 proposed actor update 是否在 fixed stale batch 上继续放大 behavior-current drift，从而提升异步 / stale LLM RL 的稳定性。

## 当前 active family

```text
CASA-v1
```

## 当前 best run

`CASA-v1_E000_R001`。这是当前 accepted baseline run；后续 CASA run 需要与它比较后才能更新 best。

## 当前 baseline run

`CASA-v1_E000_R001`。按人工确认的 E000 完成规则，超过 200 step 即视为跑好；该 run 到达 step 216，可作为 CASA-v1 stale baseline anchor。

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
accepted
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
CASA-v1_E000 -> accepted after CASA-v1_E000_R001
next_experiment advanced to CASA-v1_E001 for diagnostic code implementation
```

CASA-v1_E000_R001 已作为 baseline anchor；本轮状态同步不启动训练。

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
accepted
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
CASA-v1_E001 -> waiting_for_manual_run
next_experiment advanced to CASA-v1_E002 for minimal projection code implementation
```

CCL-001 patch review 已通过；本轮未启动训练。

### Review update

`code_reviews/codex_patch_reviews/CCL-001.md` 已给出 `pass`。E001 代码 review 通过，但实验仍未人工运行，因此 `CASA-v1_E001` 状态推进为：

```text
waiting_for_manual_run
```

---

## 代码改动 CCL-002：E002 CASA-minimal projection

### 日期

```text
2026-05-27
```

### 绑定实验

```text
CASA-v1_E002
```

### 状态

```text
accepted
```

### 产物

```text
memory/code_change_log.md
code_reviews/codex_patch_reviews/CCL-002.md
verl_sql/tests/casa/test_casa_projection.py
```

### 摘要

实现 CASA-minimal projection smoke：默认关闭；只有 `use_casa=true` 且 `casa_apply_projection=true` 时改变 FSDP actor update。projection 使用 Huberized K3 drift gradient 和真实 post-optimizer parameter displacement `u_0 = theta_tmp - theta_old`，采用 Euclidean strict branch half-space projection，并记录 `drift_pred_after`、`projection_alpha`、`projection_rate`、`projection_strength`、`update_norm`、`drift_norm`、`denominator_H` 和 `denominator_skip_rate`。

### 状态影响

```text
CASA-v1_E002 -> waiting_for_manual_run
next_experiment -> CASA-v1_E002
```

本轮只实现和审查代码，不启动训练。E003 default layer 仍保持 planned，不能在 E002 人工 run 和 projection sanity 通过前进入。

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
accepted
```

### Required Code Change

`CCL-000` 已实现 stale queue 基础机制，patch review 已 pass。`CASA-v1_E000_R001` 已验证 tau=64 stale baseline 路径，并按人工确认的 >200 step 完成规则作为 baseline anchor。

### Manual Run

已有一次手动 run：

```text
CASA-v1_E000_R001
```

该 run 是 tau=64 stale baseline artifact。运行时保留了 behavior log-prob 来源，即 `actor_rollout_ref.rollout.calculate_log_probs=True`，并记录了 stale queue metadata。

### Result / Analysis / Decision

分析文件：

```text
analysis/run_summaries/CASA-v1_E000_R001.md
```

结论：

```text
accepted
```

关键信号：

- Qwen2.5-Math-7B / GSM8K train / MATH-500 eval / GRPO / tau=64；
- best MATH-500 acc = 0.65，last MATH-500 acc = 0.574；
- last_global_step = 216；按人工确认规则，E000 超过 200 step 即视为跑好；
- behavior_logprob/current_logprob/response_mask availability 均记录为 1.0；
- raw log 中 `actor/ppo_kl` mean 约 0.159575685，max 约 3.7626152224838734。

作为 baseline anchor 时需要保留的限制：

- seed 未记录；
- `kl_spike_count` 无 canonical threshold，stability metrics 不完整；
- response length clip ratio 在后期为 1.0，且训练 reward/advantage/pg_loss 末尾为 0.0，需要确认训练语义。

下一步：推进 E001 diagnostic。后续 E001/E002/E003 对比时，应显式说明 baseline seed 缺失、KL spike threshold/count 和成本指标缺口，避免做多 seed 或可复现性 claim。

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
waiting_for_manual_run
```

### Required Code Change

`CCL-001` 已实现并通过 patch review。默认关闭；开启时只记录日志，不启用 projection。

### Decision

等待 E001 手动 run 结果。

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
waiting_for_manual_run
```

### Required Code Change

`CCL-002` 已实现并通过 patch review：实现 CASA-minimal projection、strict denominator branch 和基础 projection logs。

### Decision

等待 E002 手动 run。E002 结果必须先通过 projection sanity：`drift_pred_after <= b_B` 或显著低于 `drift_pred_before`、strict branch / denominator logs 自洽、且 main eval 不显著恶化；否则不进入 E003。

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
