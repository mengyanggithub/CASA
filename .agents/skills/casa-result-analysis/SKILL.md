---
name: casa-result-analysis
description: 分析人工上传的 CASA 实验结果，对比 baseline，判断 accepted/rejected/inconclusive，并更新研究记忆。
---

# CASA Result Analysis

## 适用场景

当用户上传手动 CASA run 的 metrics、日志、截图、notes、wandb 摘要或 config 时，使用这个 skill。

## 必读输入

1. `references/CASA_New_Idea_decoupled_revised_final.md`
2. `references/CASA_complexity_decomposition_checked.md`
3. `experiments/registry.yaml`
4. 相关的 `experiments/plans/*.md`
5. 相关的 `results/manual_runs/*`
6. `evals/metrics_schema.md`
7. `evals/success_criteria.md`
8. `evals/regression_checklist.md`
9. `memory/code_change_log.md`
10. `memory/code_invariants.md`

## 分析流程

1. 确认 run id、family id、experiment id、branch、commit、config、seed 和 baseline。
2. 检查上传结果是否包含必需 metrics；缺失则先标记缺口，不强行下结论。
3. 检查 config / eval / dataset / prompt template / behavior log-prob 是否与 baseline 可比。
4. 对比主性能、稳定性、KL spike、projection 诊断、throughput 和 wall-clock。
5. 对 CASA run，必须检查 `drift_pred_before`、`drift_pred_after`、projection rate、projection strength、`denominator_H` 和 `denominator_skip_rate` 是否自洽。
6. 判断 hypothesis 是被支持、弱支持、反驳，还是证据不足。
7. 必要时更新 failure taxonomy。
8. 在 `analysis/run_summaries/` 下写单次 run 分析。
9. 更新 `experiments/registry.yaml`、`memory/experiment_ledger.md`、`memory/next_queue.json`、`memory/decisions.md` 和 `memory/known_failure_modes.md`。

## 结论分类

必须使用下面之一：

- `accepted`
- `rejected`
- `inconclusive`
- `needs_rerun`
- `needs_ablation`
- `invalid_result`

不能因为单个指标提升就标记为 accepted。必须按照 `evals/success_criteria.md` 判断。

## 输出格式

分析必须包含：

- 结果完整性检查；
- 与 baseline 的差异；
- 支持或反驳的 hypothesis；
- CASA layer / minimal / enhanced 归属；
- 可能 confounders；
- 代码实现风险；
- 下一步建议。
