---
name: casa-code-change-review
description: 审查 Codex 对 CASA 代码的改动，重点检查深度学习、RL、optimizer 和 CASA projection 实现风险，并更新代码改动记忆。
---

# CASA Code Change Review

## 适用场景

当 Codex 修改训练、模型、optimizer、数据、日志、eval、config 或 CASA projection 代码之后，使用这个 skill。

## 必读输入

1. `references/CASA_New_Idea_decoupled_revised_final.md`
2. `references/CASA_complexity_decomposition_checked.md`
3. `memory/code_invariants.md`
4. `memory/code_change_log.md`
5. `experiments/plans/` 下的相关实验计划
6. `evals/regression_checklist.md`
7. git diff 或改动文件

## 审查清单

必须检查：

- tensor shape 和 broadcasting；
- dtype / device 静默变化；
- current policy 与 behavior policy log-prob 混淆；
- response mask / prompt template / tokenization 一致性；
- `u_0` 是否是 post-optimizer proposed delta，而不是裸梯度；
- `m_B(u_0)=d_B^{*T}u_0`、`a_B` 和 `b_B` 符号是否混淆；
- strict denominator branch 是否实现并记录 `denominator_H` / `denominator_skip_rate`；
- Huberized K3 positive tail gradient sign；
- Fisher-derived metric 命名和 metric source；
- Omega_B / log1p 是否只作为 risk modifier，不改变 drift direction；
- layer local budget coverage check；
- CASA-k / multi-version 是否仍为 deferred system extension；
- 必需日志字段是否完整；
- train / eval config 是否分叉；
- seed、data split、checkpoint 兼容性。

## 输出要求

在下面目录创建 patch review：

```text
code_reviews/codex_patch_reviews/<CCL-id>.md
```

同时更新：

- `memory/code_change_log.md`
- `experiments/registry.yaml`
- 如果改动绑定了 active experiment，也更新 `memory/experiment_ledger.md`

## 审批规则

如果出现以下情况，不要批准 patch：

- CASA 诊断日志缺失；
- behavior/current log-prob 来源无法确认；
- projection 符号无法通过 sanity check；
- optimizer displacement 与裸梯度混用；
- strict branch 或 denominator logs 缺失；
- eval 口径被改动但没有记录。
