---
name: casa-idea-planner
description: 规划、筛选和排序 CASA 实验 idea；不启动训练。用于 hypothesis 生成、下一轮实验选择、消融设计和 next queue 更新。
---

# CASA Idea Planner

## 适用场景

当用户要求提出新的 CASA idea、排序实验优先级、设计消融实验、决定下一步跑什么，或判断是否开启 CASA-v2 时，使用这个 skill。

## 必读输入

1. `references/CASA_New_Idea_decoupled_revised_final.md`
2. `references/CASA_complexity_decomposition_checked.md`
3. `memory/project_brief.md`
4. `memory/legacy_casa_summary.md`
5. `experiments/registry.yaml`
6. `memory/hypotheses.md`
7. `memory/known_failure_modes.md`
8. `evals/success_criteria.md`
9. `memory/decisions.md`

## 工作流程

1. 确认当前 active family、current baseline、current best 和 next experiment。
2. 检查是否已有 baseline anchoring；若没有，优先规划 baseline，而不是继续加方法。
3. 区分 CASA principle、CASA-minimal、CASA-default、CASA-enhanced 和 CASA-system。
4. 按信息增益、实现成本、归因清晰度、失败可诊断性和代码风险排序。
5. 每个实验优先只改变一个受控变量。
6. 不轻易提出新 family；只有核心假设失败或代码堆积不可审查时才建议重开。
7. 将选中的 idea 写入 `memory/next_queue.json`。
8. 如果 idea 被提升为具体实验，在 `experiments/plans/` 下创建计划，并更新 `experiments/registry.yaml` 和 `memory/experiment_ledger.md`。

## 输出要求

每个实验建议必须包含：

- canonical experiment id；
- family id；
- hypothesis；
- baseline；
- 是否需要代码改动；
- 人需要手动运行什么；
- 必需 metrics；
- 预期 signal；
- 主要风险；
- stop condition；
- success / failure / inconclusive 判断标准。

## 禁止事项

- 不要跳过 baseline 直接堆新机制。
- 不要把 default / enhanced / system 层混进 CASA-minimal。
- 不要把 CASA-k、multi-version 或 active-set top-k 放入第一轮 MVP。
- 不要把单个 lucky seed 当成 accepted。
- 不要把旧 Casa-v1 / Casa-v2 名称直接复用为新 active ID。
