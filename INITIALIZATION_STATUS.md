# 初始化状态（revised-final 初始化版）

## 已完成

- Active source 已更新为 `references/CASA_New_Idea_decoupled_revised_final.md`。
- Supporting decomposition / planning guide 已登记为 `references/CASA_complexity_decomposition_checked.md`。
- Legacy source `references/CASA_New_Idea_decoupled.md` 已保留为 provenance，但不再作为 active source。
- 已重新计算 active、supporting 和 legacy source 的 SHA256。
- 已按 CASA principle / minimal / default / enhanced / system 分层重排 workspace 初始化文件。
- 已将实验阶梯重排为 E000 -> E001 -> E002 -> E003，E004/E005 deferred。
- 已更新 README、AGENTS、skills、memory、experiments、evals、analysis、docs 和 templates 的 revised-final 术语。

## 当前 next experiment

```text
CASA-v1_E000
```

## 当前实验状态

```text
current_best_run: null
current_baseline_run: null
experiments_started: false
```

没有启动训练、eval、benchmark、wandb、tensorboard 或 RL 实验。没有创建真实 results 或 run analysis artifact。

## 推荐下一步

1. 创建 baseline 分支或 worktree：

```bash
git switch -c family/CASA-v1
git tag -a baseline/CASA-v1-start -m "CASA-v1 revised-final clean starting point"
git worktree add ../casa-CASA-v1-E000 -b exp/CASA-v1/E000-baseline
```

2. 用户手动跑或补齐 stale baseline。
3. 把结果放入 `results/manual_runs/CASA-v1_E000_R001/`。
4. 让 Codex 使用 `$casa-result-analysis` 分析。
