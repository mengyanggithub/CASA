# CASA 实验主账本

本文件只记录 revised-final 初始化后的 active 实验迭代。旧实验总结放在 `memory/legacy_casa_summary.md`。

## 当前 active family：CASA-v2（2026-07-05，D012）

```text
CASA-v2 status: active
parent_family: CASA-v1
parent_tag: freeze/CASA-v1-single-seed-negative
parent_commit: 5d3b2ff14fc4bab3de13a15bfa304232655805ac
source_file: references/CASA_v2.md
```

CASA-v2 的核心机制是 Boundary Alignment for Stale-policy Adaptation：不再压制普通 behavior-current drift，而是只控制已经越过 sequence-level IS boundary 的 violation growth。

关键转向：

```text
CASA-v1: d_B^T u_0 > budget 被解释为 harmful stale drift amplification
CASA-v2: d_B^T u_0 > 0 只在 d_B 来自 out-of-bound sequence IS violation 时才触发
```

打开 CASA-v2 的原因不是 CASA-v1 的投影公式错误，而是 V1 的控制目标过宽：tau=16 健康训练中 raw drift alignment 几乎总为正，可能主要反映正常 learning drift。CASA-v2 将干预目标收窄到 sequence log-ratio 已越过 `[ell, u]` 的样本。

本轮只初始化研究文件和计划文件；未修改训练代码、未启动训练、未创建 CCL-006/CCL-007。

## CASA-v1 冻结前目标

验证 CASA-v2 是否能在不误伤 tau16 正常学习的前提下，抑制 high-staleness regime 中已经越界的 sequence-level IS ratio violation growth。

## 当前 best run

当前没有 CASA-v2 candidate best run。

## 当前 baseline run

当前没有 CASA-v2 自有 baseline run。

历史可参考 anchor：

```text
CASA-v1_E000_R002
```

限制：该 run 是 tau=16 single-seed/interrupted baseline，只能作为工程迭代参考，不是 CASA-v2 accepted baseline 或 paper-level baseline。

---

## CASA-v2 迭代 000：baseline anchor / clean starting point

### 实验 ID

```text
CASA-v2_E000
```

### Plan

```text
experiments/plans/CASA-v2_E000_baseline_anchor.md
```

### 状态

```text
planned
```

### Hypothesis

CASA-v2 必须先从干净 frozen CASA-v1 起点建立可比较 baseline 和 provenance，避免后续 boundary diagnostic / projection 归因混乱。

### Required Code Change

```text
none
```

E000 只固定 baseline / provenance，不写训练代码。

### Manual Run

尚无 CASA-v2 manual run。若执行，应登记为：

```text
CASA-v2_E000_R001
```

优先 tau16 baseline，再 tau64 baseline。所有 run 必须关闭 CASA projection，并保留 behavior log-prob。

### Decision

```text
decision: null
```

---

## CASA-v2 迭代 001：sequence IS boundary diagnostic, no projection

### 实验 ID

```text
CASA-v2_E001
```

### Plan

```text
experiments/plans/CASA-v2_E001_boundary_diagnostic.md
```

### 状态

```text
needs_code_change
```

### Hypothesis

sequence-level IS boundary violation `V_B` 和 boundary amplification `d_B^T u_0` 能解释或预测 high-staleness 下 KL / grad / entropy spike，并比 CASA-v1 raw drift 更少混淆正常 learning drift。

### Required Code Change

预计下一条代码改动：

```text
CCL-006
```

本初始化未创建该 CCL。真正改训练代码时必须同步更新 `memory/code_change_log.md`、`code_reviews/codex_patch_reviews/`、`experiments/registry.yaml` 和本账本。

### Decision

```text
decision: null
```

E001 通过前，不进入 E002 projection。

---

## CASA-v2 迭代 002：boundary projection MVP

### 实验 ID

```text
CASA-v2_E002
```

### Plan

```text
experiments/plans/CASA-v2_E002_boundary_projection_mvp.md
```

### 状态

```text
planned
```

### Hypothesis

如果 E001 证明 boundary violation 与 instability 有可解释关系，则最小欧氏 projection 可以让 `d_B^T u_star <= 0`，从而抑制 out-of-bound sequence IS violation growth，同时在 tau16 上 do no harm。

### Required Code Change

预计后续代码改动：

```text
CCL-007
```

本初始化未创建该 CCL。E002 必须等 E000/E001 完成或明确后再进入。

### Decision

```text
decision: null
```

---

## Family 状态：FROZEN（2026-06-18，D011）

```text
CASA-v1 status: frozen
frozen_reason: single-seed clearly negative result under resource constraints
retrospective: reports/milestones/CASA-v1_single_seed_negative_retrospective.md
comparison: analysis/comparisons/CASA-v1_E000_E003_single_seed_summary.md
```

在 tau=16 单 seed 下，CASA-minimal projection 明显负向（E002_R002 坍塌、E002_R004 净负），机制本身正确（非 bug、非 eval 口径错误），E001/E003 从未运行。核心假设标记为 `contradicted_on_observed_run`（CASA-minimal 稳定性收益）/`inconclusive`（E001 前提、E003 default layer）。非多 seed 统计证伪。

D012 之后，CASA-v1 保持 frozen；CASA-v2 是新的 active family。CASA-v2 的核心机制不同，不等于继续 patch CASA-v1 raw drift projection。

## 当前目标

验证 `CASA-v1`：控制 proposed actor update 是否在 fixed stale batch 上继续放大 behavior-current drift，从而提升异步 / stale LLM RL 的稳定性。

## CASA-v1 family 记录

```text
CASA-v1
```

## CASA-v1 best run 记录

当前没有有效 CASA candidate best run。先前登记的 `CASA-v1_E000_R001` 因用户确认跑错，已不再作为有效 run；`CASA-v1_E002_R002` 已分析为当前 zero-budget minimal 配置的 rejected run。

## CASA-v1 baseline run 记录

当前 baseline run：

```text
CASA-v1_E000_R002
```

该 run 是 tau=16 single-seed stale baseline anchor，step 264/280 后 SIGTERM，但超过本轮 `memory/known_failure_modes.md` 记录的 200-step 完成阈值。它可作为 E002_R002 的当前比较锚点，但不是最终 paper baseline。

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
CASA-v1_E000 -> needs_rerun
next_experiment -> CASA-v1_E000
```

先前登记的 `CASA-v1_E000_R001` 因用户确认跑错，已从有效 baseline 记录中移除；本轮状态同步不启动训练。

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
needs_rerun
```

### Required Code Change

`CCL-000` 已实现 stale queue 基础机制，patch review 已 pass。先前登记的 `CASA-v1_E000_R001` 因用户确认跑错，不能验证 baseline 路径；E000 需要重新登记或重跑有效 manual run。

### Manual Run

当前有效手动 run：

```text
CASA-v1_E000_R002
```

关键结果：

- tau=16；
- config seed / data_loader_seed = 42；
- behavior/current log-prob 在 CSV 中均为 available；
- step 264/280 后 SIGTERM；
- MATH-500 eval best = 0.770，last recorded eval = 0.762；
- baseline 有 KL / response length transient spike，但 step 201-264 训练 reward 和 eval 恢复。

### Result / Analysis / Decision

分析文件：

```text
analysis/run_summaries/CASA-v1_E000_R002.md
analysis/comparisons/CASA-v1_E000_R002_vs_CASA-v1_E002_R002.md
```

Decision：

```text
decision: accepted
```

下一步：后续 E001/E002 tau=16 分析可以使用 `CASA-v1_E000_R002` 作为当前有限 baseline anchor；最终论文级 baseline 仍需要多 seed / full target steps。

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
frozen (was needs_ablation)
```

### Required Code Change

`CCL-002` 已实现并通过 patch review：实现 CASA-minimal projection、strict denominator branch 和基础 projection logs。`CCL-005` 新增 R003/R004 launch wrappers。

### Decision

手动 run（全部跑在同一份修复后 CASA 代码上、seed=42、tau=16）：

```text
CASA-v1_E002_R002  projection ON, budget=0     -> 坍塌
CASA-v1_E002_R003  projection OFF (control)     -> 健康，≈baseline
CASA-v1_E002_R004  projection ON, budget=0.05   -> 净负 + 放大不稳定性
```

分析文件：

```text
analysis/run_summaries/CASA-v1_E002_R002.md
analysis/comparisons/CASA-v1_E000_R002_vs_CASA-v1_E002_R002.md
analysis/comparisons/CASA-v1_E000_E003_single_seed_summary.md
reports/milestones/CASA-v1_single_seed_negative_retrospective.md
```

关键结果（单 seed）：

- 机制 smoke 通过：R002 `drift_pred_before>0` 162/163、`drift_pred_after>1e-6` 0/163、`denominator_skip_rate` 0/163、`drift_grads_all_none` 0/163；
- R002（budget=0）eval best 0.724@90，但 step150/155=0.000、step160=0.008；
- R004（budget=0.05）全程净负：best 0.744@45 -> 谷底 0.046@180 -> 0.588@260，且 grad_norm max 516、ppo_kl max 10.28、rollout_corr/kl mean 5.67（最差）；
- R003（projection off）健康：best 0.758 / last 0.730、throughput 1168≈baseline、无 memory regression -> 坍塌来自 projection 干预本身；
- provenance 澄清：R002 commit 字段是 HEAD，运行时已含 FSDP fix（CSV 有 fix-only 列 `casa/drift_grads_all_none`），无 pre-fix confounder。

Decision：

```text
decision: rejected (E002 config)
experiment_status: frozen
family_decision: D011 freeze_due_to_negative_result_and_resource_limit
```

结论：machine smoke 通过但 CASA-minimal projection 在 tau=16 单 seed 上明显负向。budget 是单调 harm-dial。family 于 2026-06-18 frozen。D011 当时的 practical decision 是：**不**进入 E003、**不**自动开 CASA-v2、**不**补 seed。D012 后开启的 CASA-v2 是新机制 family，不是继续 patch CASA-v1 raw drift projection。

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
frozen (was planned; never run)
```

### Required Code Change

预计需要 `CCL-003`：实现 CASA-default layer 和完整诊断日志。`CCL-003` 仍为 planned，从未实现。

### Decision

```text
decision: inconclusive (never run)
```

E002 minimal 在 tau=16 单 seed 上明显负向、family frozen（D011），按计划前置条件不进入 E003。default-layer 假设保持 `inconclusive`（未测），**非**证伪。

---

## Deferred：enhanced / system backlog

```text
CASA-v1_E004 = enhanced risk controller ablation
CASA-v1_E005 = system extensions / appendix
```

E004/E005 当前状态为 `deferred`。它们不应排在 E000/E001/E002/E003 前。
