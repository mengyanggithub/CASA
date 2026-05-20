# CASA revised-final idea 到工作区文件映射

本文件用于核实 revised-final idea 如何进入工作区，并说明 active source、supporting decomposition 和 legacy source 的职责边界。

## Source Roles

```text
active_source: references/CASA_New_Idea_decoupled_revised_final.md
planning_guide: references/CASA_complexity_decomposition_checked.md
legacy_source: references/CASA_New_Idea_decoupled.md
```

Active source 定义 CASA 主线：

```text
Counterfactual Alignment for Stale-policy Adaptation
```

核心表述：

```text
CASA controls whether the proposed actor update counterfactually amplifies stale behavior-current drift.
```

Planning guide 负责把复杂方案拆成 CASA principle、CASA-minimal、CASA-default、CASA-enhanced、CASA-system 和 paper experiment package。Legacy source 只保留 provenance。

## 映射表

| revised-final / decomposition 内容 | 工作区承载文件 | 用途 |
|---|---|---|
| Active source integrity | `references/SOURCE_INTEGRITY.md` | 记录 active / supporting / legacy 的路径和 SHA256。 |
| CASA principle | `memory/project_brief.md`、`experiments/families/CASA-v1.md` | 定义 update-level stale drift alignment control。 |
| CASA-minimal | `experiments/plans/CASA-v1_E002_casa_minimal_projection.md`、`memory/code_change_log.md` | 固定 batch drift + half-space projection 的最小验证。 |
| CASA-default | `experiments/plans/CASA-v1_E003_casa_default_layer_mvp.md`、`memory/code_invariants.md` | Huberized K3、sqrt-Fisher-derived metric、risk-adaptive budget 和 post-optimizer CASA-layer。 |
| CASA-enhanced | `memory/hypotheses.md`、`memory/next_queue.json` | Omega_B、log1p、layer budget allocation 和 CASA-full oracle 的 ablation。 |
| CASA-system | `memory/hypotheses.md`、`experiments/registry.yaml` | CASA-k、multi-version 和 active-set top-k，作为 deferred / appendix。 |
| Diagnostic fields | `evals/metrics_schema.md`、`evals/success_criteria.md` | 统一 `casa/huber_k3_drift`、alignment、denominator 和 projection 日志。 |
| Projection invariants | `memory/code_invariants.md`、`evals/regression_checklist.md`、`templates/code_change_review_template.md` | 检查 strict branch、budget 语义、Fisher-derived 命名和 layer coverage。 |
| Experiment ladder | `experiments/registry.yaml`、`memory/experiment_ledger.md`、`memory/next_queue.json` | E000 -> E001 -> E002 -> E003，E004/E005 deferred。 |
| Manual runs and analysis | `results/manual_runs/README.md`、`analysis/run_summaries/README.md`、`analysis/comparisons/README.md` | 只放用户手动结果和 Codex 分析，不伪造 run artifact。 |

## 审核结论

- Active source 已更新为 `references/CASA_New_Idea_decoupled_revised_final.md`。
- `references/CASA_complexity_decomposition_checked.md` 已登记为 planning guide，不替代 active source。
- `references/CASA_New_Idea_decoupled.md` 已降级为 legacy / superseded provenance。
- 实验尚未开始，允许重排 planned E000-E005。
- 工作区不再引用不存在的 `zh_working_copy` 文件作为保留副本。
