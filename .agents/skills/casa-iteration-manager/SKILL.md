---
name: casa-iteration-manager
description: 跨会话维护 CASA 的 idea、代码、结果、分析、决策闭环；用于状态同步、family 管理和文件一致性检查。
---

# CASA Iteration Manager

## 适用场景

当用户要求继续 CASA 迭代、对齐文件状态、更新 status，或决定继续当前 family / 开启新 family 时，使用这个 skill。

## 必读输入

1. `references/CASA_New_Idea_decoupled_revised_final.md`
2. `references/CASA_complexity_decomposition_checked.md`
3. `memory/project_brief.md`
4. `memory/legacy_casa_summary.md`
5. `experiments/registry.yaml`
6. `memory/experiment_ledger.md`
7. `memory/code_invariants.md`
8. `memory/known_failure_modes.md`
9. 当前任务相关 plan / result / analysis

## 状态机

每个实验应按下面流程推进：

```text
idea -> planned -> needs_code_change -> code_changed_waiting_review -> waiting_for_manual_run -> result_uploaded -> analyzed -> accepted/rejected/inconclusive
```

允许的异常状态：

```text
deferred
needs_rerun -> result_uploaded
needs_ablation -> planned
invalid_result -> planned 或 archived
```

## 必须维护的一致性

每轮结束时，检查下面文件是否一致：

- `experiments/registry.yaml`
- `memory/experiment_ledger.md`
- `memory/code_change_log.md`
- `memory/next_queue.json`
- `memory/decisions.md`
- `analysis/run_summaries/`

## 一致性检查问题

- registry 中的 active experiment 是否有 plan file？
- next_queue 中的 experiment 是否在 registry 中存在？
- code_change_log 中的 CCL 是否被 registry 引用？
- run summary 是否引用了真实 run folder？
- decision 是否与 success criteria 一致？
- 是否把旧 Casa-v1 / Casa-v2 混进了新 CASA-v1？
- 是否把 CASA-k / multi-version 提前放入 E002/E003？

## Family 管理

如果失败是局部实现或超参问题，且代码仍可审查，继续当前 family。

只有在下面情况之一成立时，才开启新 family：

- 当前 family 的核心假设被反驳；
- 修补正在变成大范围、不可追踪的 patch；
- eval 语义被发现错误；
- accepted 代码改动无法从失败改动中隔离；
- 新机制与当前方法在本质上不同。

冻结一个 family 时，更新：

- `experiments/families/CASA-vX.md`
- `experiments/registry.yaml`
- `memory/decisions.md`
- `memory/known_failure_modes.md`
