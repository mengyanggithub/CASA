# 手动实验结果上传指南

因为训练环境只能由用户手动运行，每次 run 结束后，请把结果整理到：

```text
results/manual_runs/<RUN_ID>/
```

例如：

```text
results/manual_runs/CASA-v1_E000_R001/
  metrics.json
  config.yaml
  notes.md
  commit.txt
  logs.txt
```

## 最小必需文件

### metrics.json

包含主指标、稳定性指标和成本指标。CASA diagnostic / projection run 还需要 `evals/metrics_schema.md` 中的 CASA 字段。

### config.yaml

包含模型、数据、算法、tau、seed、batch size、optimizer、CASA 开关、CASA mode、drift proxy、metric source 和 budget 配置。

### notes.md

包含观察到的异常、训练是否中断、是否 resume、是否有环境问题，以及 run 是否与 baseline 可比。

### commit.txt

包含 branch、commit hash、是否 dirty working tree。

## 上传后让 Codex 做什么

```text
请使用 casa-result-analysis 分析 results/manual_runs/<RUN_ID>/，并更新 registry、ledger、next_queue 和 decisions。
```

## 当前 planned run 顺序

```text
CASA-v1_E000_R001  # baseline anchoring
CASA-v1_E001_R001  # diagnostic logging only
CASA-v1_E002_R001  # CASA-minimal projection
CASA-v1_E003_R001  # CASA-default layer
```
