# CASA Codex 实验工作区（revised-final 初始化版）

本工作区用于管理 revised-final CASA 实验流程。当前 active family 是：

```text
CASA-v1 = Counterfactual Alignment for Stale-policy Adaptation
```

核心约束：训练和实验运行只能由人手动执行；Codex 负责 idea 设计、计划、代码改动、代码审查、结果分析、长期记忆维护和下一轮建议。

## 当前 source 状态

- Active source-of-truth: `references/CASA_New_Idea_decoupled_revised_final.md`
- Experiment planning / method decomposition guide: `references/CASA_complexity_decomposition_checked.md`
- Legacy / superseded source retained for provenance: `references/CASA_New_Idea_decoupled.md`

旧 source 不再作为 active source、current source 或 must-read primary idea。此前文档中提到的 `zh_working_copy` 文件当前不存在，不再作为保留文件引用。

## 当前初始化状态

本 workspace 已按 revised-final idea 重新初始化。实验尚未开始：

- `current_best_run: null`
- `current_baseline_run: null`
- 未创建真实 run analysis
- 未创建实验结果目录

CASA 核心定义统一为：

```text
CASA controls whether the proposed actor update counterfactually amplifies stale behavior-current drift.
```

## Planned Ladder

当前推荐实验阶梯是：

```text
CASA-v1_E000 = baseline reconstruction / baseline anchoring
CASA-v1_E001 = staleness alignment diagnostic, no projection
CASA-v1_E002 = CASA-minimal projection smoke / proof-of-concept
CASA-v1_E003 = CASA-default layer MVP
```

Deferred / backlog：

```text
CASA-v1_E004 = enhanced risk controller ablation
CASA-v1_E005 = system extensions / appendix
```

当前 recommended next experiment 仍从 `CASA-v1_E000` baseline anchoring 开始。不要从 diagnostic 直接跳到 full default CASA-layer，也不要把 CASA-k / multi-version 作为第一轮 MVP。

## 推荐使用顺序

1. 让 Codex 读取 `AGENTS.md`。
2. 让 Codex 按读取顺序读取 revised-final source、complexity decomposition、memory 和 registry。
3. 先完成 `CASA-v1_E000`，固定 baseline、配置、commit、指标口径。
4. 再做 `CASA-v1_E001`，只记录 alignment diagnostic，不做 projection。
5. E001 有正向诊断信号后，再做 `CASA-v1_E002` CASA-minimal projection smoke。
6. E002 验证 projection 机制自洽后，再做 `CASA-v1_E003` CASA-default layer MVP。
7. 每次 Codex 改代码后，必须更新 `memory/code_change_log.md`、`code_reviews/codex_patch_reviews/` 和 `experiments/registry.yaml`。
8. 用户手动跑实验后，把结果放到 `results/manual_runs/<RUN_ID>/`，再让 Codex 分析。

## 核心文件

```text
AGENTS.md                              # Codex 项目级工作规则
.agents/skills/                       # CASA 专用 Codex skills
references/                           # active source、planning guide、legacy provenance
memory/project_brief.md               # 当前项目目标与方法分层定义
memory/legacy_casa_summary.md         # 重启前旧 CASA 经验总结
memory/experiment_ledger.md           # 新 CASA 实验主账本
memory/code_change_log.md             # Codex 代码改动账本
memory/code_invariants.md             # 深度学习 / CASA 实现不变量
experiments/registry.yaml             # family / experiment / run / code change 总索引
experiments/families/                 # CASA-vX 方法线定义
experiments/plans/                    # 具体实验计划
results/manual_runs/                  # 用户手动跑出来的结果
analysis/run_summaries/               # Codex 的单次 run 分析
analysis/comparisons/                 # Codex 的多实验对比
docs/                                 # Git、Codex 操作、上传结果指南
templates/                            # 计划、结果、分析、代码审查模板
```

## 命名规则

```text
CASA-v1              # 方法家族 / 实验版本线
CASA-v1_E001         # 具体实验 idea / 实验计划
CASA-v1_E001_R001    # 用户手动跑出的一次结果
CCL-001              # Codex 做过的一次代码改动
```
