# results/manual_runs

每个手动 run 一个目录：

```text
results/manual_runs/<RUN_ID>/
```

建议包含：

```text
metrics.json
config.yaml
notes.md
commit.txt
artifact_paths.md
log_path.txt
training_metrics.csv
launch_script path in metrics/artifact_paths when provided
logs.txt 或日志链接摘要
```

实验 / run ID 到训练启动脚本的全局路径映射记录在 `experiments/launch_scripts.yaml`；单个 run 目录仍在 `metrics.json` 和 `artifact_paths.md` 中记录实际使用的脚本路径。

Codex 分析结果后，会在 `analysis/run_summaries/` 生成对应分析。

本次 revised-final 初始化没有创建真实 manual run 目录。
