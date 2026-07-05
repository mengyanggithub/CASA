# CASA-v2_E000: Baseline Anchor / Clean Starting Point

## 状态

```text
planned
```

## 目的

在写 CASA-v2 训练代码之前，确认新 family 的 baseline 和 provenance。E000 不引入 CASA-v2 projection，也不改变训练逻辑。

## Hypothesis

CASA-v2 必须先从干净的 frozen CASA-v1 起点建立可比较 baseline，否则后续 boundary diagnostic / projection 的收益或退化无法归因。

## 起点

```text
family_id: CASA-v2
parent_family: CASA-v1
parent_tag: freeze/CASA-v1-single-seed-negative
parent_commit: 5d3b2ff14fc4bab3de13a15bfa304232655805ac
source_file: references/CASA_v2.md
```

## 需要代码改动

```text
none
```

E000 只使用已存在的 stale rollout / baseline launch 能力。Codex 不启动训练。

## baseline 来源

当前可作为历史 anchor 的结果：

```text
CASA-v1_E000_R002
```

限制：

- tau=16；
- single seed；
- interrupted but >200-step threshold；
- 只可作为工程迭代 anchor，不是 paper-level baseline。

CASA-v2 如果要形成自己的 run，应登记为：

```text
CASA-v2_E000_R001
```

## 手动运行建议

优先顺序：

1. tau16 baseline，用于 do-no-harm 对照；
2. tau64 baseline，用于 high-staleness stability 对照；
3. tau128 baseline，仅当 tau64 不足以形成 high-staleness 判断。

运行时必须保持：

- `use_casa=false`；
- `use_casa_diagnostics=false`；
- `casa_apply_projection=false`；
- `actor_rollout_ref.rollout.calculate_log_probs=True`，以保留 behavior log-prob provenance；
- train/eval 数据、prompt template、reward 和 eval 口径与 CASA-v1 baseline 可比。

## 必需结果文件

```text
results/manual_runs/CASA-v2_E000_R001/
  metrics.json
  config.yaml
  notes.md
  logs_excerpt.txt
  training_metrics.csv 或 wandb_export.csv
  commit.txt
  artifact_paths.md
```

## 成功标准

- baseline run 可追踪 commit / branch / launch script；
- behavior log-prob 可用；
- no CASA projection；
- eval、KL、grad norm、entropy、response length、throughput 字段足够和 E001/E002 对比；
- 没有无记录改变数据、eval 或 optimizer 语义。

## 下一步

E000 baseline anchor 明确后，进入：

```text
CASA-v2_E001_boundary_diagnostic
```

E001 才需要 logging-only 代码改动。
