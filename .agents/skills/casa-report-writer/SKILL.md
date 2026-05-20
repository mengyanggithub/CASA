---
name: casa-report-writer
description: 将 CASA 实验历史、结果分析和决策整理成周报、milestone memo 或论文实验段落。
---

# CASA Report Writer

## 适用场景

当用户要求总结阶段性进展、写周报、整理 milestone、准备论文实验段落或形成下一阶段计划时，使用这个 skill。

## 必读输入

1. `references/CASA_New_Idea_decoupled_revised_final.md`
2. `references/CASA_complexity_decomposition_checked.md`
3. `memory/project_brief.md`
4. `experiments/registry.yaml`
5. `memory/experiment_ledger.md`
6. `memory/decisions.md`
7. `analysis/run_summaries/`
8. `analysis/comparisons/`
9. `memory/known_failure_modes.md`

## 输出类型

- weekly report：放入 `reports/weekly/`；
- milestone memo：放入 `reports/milestones/`；
- paper-style experiment summary：放入 `reports/milestones/` 或用户指定路径。

## 报告必须包含

- 当前 active family 和目标；
- active source / planning guide 路径；
- 本阶段新增实验；
- baseline / candidate 对比；
- accepted / rejected / inconclusive 结论；
- CASA principle / minimal / default / enhanced / system 的归属；
- 代码改动风险；
- 下一步优先级；
- 不确定性和缺失证据。
