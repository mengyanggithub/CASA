# CASA-v1_E000：baseline reconstruction / baseline anchoring

## 状态

```text
planned
```

## 目的

在实现 CASA projection 前，固定 baseline、配置、commit、指标口径和日志字段，避免后续实验无法归因。

## Hypothesis

如果 baseline 没有固定，则任何 CASA-minimal 或 CASA-default 的收益或失败都无法可靠解释。

## 手动运行要求

用户手动运行一个 stale baseline，不启用 CASA。优先使用 revised-final 推荐设置：

- Model：Qwen2.5-Math-7B；资源不足可先用小模型 sanity check。
- Train：GSM8K。
- Eval：MATH-500。
- RL algorithm：GRPO 或 PPO-style actor update。
- Staleness：tau = 64。
- Seeds：MVP 阶段至少 3 个；先可用 1 个 smoke run 验证日志。

## 必需上传内容

放入：

```text
results/manual_runs/CASA-v1_E000_R001/
```

至少包含：

```text
metrics.json 或 metrics.md
config.yaml
notes.md
logs.txt 或 wandb/tensorboard 链接摘要
commit.txt
```

## 必需指标

- best validation accuracy；
- last validation accuracy；
- KL spike count；
- training throughput；
- wall-clock time；
- seed；
- tau；
- model / train dataset / eval dataset；
- RL algorithm；
- commit / branch / config hash；
- behavior log-prob availability。

## 判定

E000 不追求 accepted / rejected；它的目标是形成可比较 baseline。

有效 baseline 条件：

- run id、commit、config、seed 可追踪；
- 主要指标和稳定性指标齐全；
- eval 口径与后续 CASA 实验一致；
- 日志足以比较 KL spike / validation dip；
- behavior log-prob availability 已记录。

如果不满足，标记为 `invalid_result` 或 `needs_rerun`。
