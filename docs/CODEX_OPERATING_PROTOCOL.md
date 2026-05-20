# Codex 操作协议

## 1. 设计实验

使用 `$casa-idea-planner`。

输入：

```text
references/CASA_New_Idea_decoupled_revised_final.md
references/CASA_complexity_decomposition_checked.md
memory/project_brief.md
experiments/registry.yaml
memory/hypotheses.md
memory/known_failure_modes.md
```

输出：

```text
experiments/plans/<EXPERIMENT_ID>.md
memory/next_queue.json
memory/experiment_ledger.md
experiments/registry.yaml
```

规划时必须保持 E000 baseline -> E001 diagnostic -> E002 CASA-minimal -> E003 CASA-default 的顺序。CASA-k、multi-version 和 active-set top-k 只进入 deferred system / appendix 阶段。

## 2. 改代码

使用 `$casa-code-change-review` 做审查前后闭环。

Codex 可以改代码，但不能启动训练。改完后必须更新：

```text
memory/code_change_log.md
code_reviews/codex_patch_reviews/<CCL-id>.md
experiments/registry.yaml
```

代码改动必须绑定明确实验：

```text
CCL-001 -> CASA-v1_E001 diagnostic logging only
CCL-002 -> CASA-v1_E002 CASA-minimal projection
CCL-003 -> CASA-v1_E003 CASA-default layer implementation
```

## 3. 人手动跑实验

用户运行训练 / eval，把结果放入：

```text
results/manual_runs/<RUN_ID>/
```

Codex 不启动训练、eval、benchmark、wandb 或 tensorboard。

## 4. 分析结果

使用 `$casa-result-analysis`。

输出：

```text
analysis/run_summaries/<RUN_ID>.md
memory/experiment_ledger.md
experiments/registry.yaml
memory/next_queue.json
memory/decisions.md
```

## 5. 管理状态

使用 `$casa-iteration-manager` 对齐状态、检查 registry、判断是否继续 family 或 freeze。
