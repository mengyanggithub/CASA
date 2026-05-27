# CASA Decisions / 决策记录

## D001：重新开始后的 active family 定为 CASA-v1

```text
date: 2026-05-14
status: archived
superseded_by: D005
```

理由：用户希望从新 idea 重新开始，旧 Casa-v1 / Casa-v2 只作为历史背景，不污染新的主账本。该决策仍保留，但 active source 已由 D005 更新。

## D002：旧 source 保留为 provenance

```text
date: 2026-05-14
status: archived
superseded_by: D005
```

旧 `references/CASA_New_Idea_decoupled.md` 保留为 legacy / superseded provenance，不再作为 active source-of-truth。

## D003：第一轮顺序必须 baseline -> diagnostic -> projection

```text
date: 2026-05-14
status: accepted
```

理由：直接实现 CASA-layer 容易出现代码堆积但无法判断是 idea 错、实现错、baseline 错还是 eval 错。先固定 baseline，再验证 alignment 诊断，最后实现 projection。

## D004：multi-version active-set projection 暂不进入第一轮

```text
date: 2026-05-14
status: accepted
```

理由：multi-version extension 有论文潜力，但会显著增加实现复杂度。只有在 single / top-1 behavior version 的 alignment、minimal projection 和 default layer 有正向信号后，再进入后续 system / appendix 阶段。

## D005：active source updated to revised-final

```text
date: 2026-05-19
status: accepted
```

Active source-of-truth 更新为：

```text
references/CASA_New_Idea_decoupled_revised_final.md
```

Supporting decomposition / planning guide 登记为：

```text
references/CASA_complexity_decomposition_checked.md
```

旧 source：

```text
references/CASA_New_Idea_decoupled.md
```

只作为 legacy / superseded source retained for provenance。

## D006：实验阶梯按 CASA 层级拆分

```text
date: 2026-05-19
status: accepted
```

在任何 run 开始前，将 planned ladder 拆为：

```text
E000 baseline anchoring
E001 diagnostic, no projection
E002 CASA-minimal projection smoke
E003 CASA-default layer MVP
```

理由：避免把 default / enhanced / system 组件塞进最小 projection claim，保证每一步可诊断。

## D007：CASA-k 和 multi-version deferred

```text
date: 2026-05-19
status: accepted
```

CASA-k、multi-version top-k constraints 和 active-set small QP 属于 CASA-system / appendix extension。它们不继承 exact per-step fixed-batch projection guarantee，不进入第一轮 MVP。

## D008：CASA-v1_E000_R001 作为 baseline anchor

```text
date: 2026-05-27
status: accepted
run_id: CASA-v1_E000_R001
analysis_file: analysis/run_summaries/CASA-v1_E000_R001.md
```

理由：用户确认 E000 的人工完成规则为超过 200 step 即视为跑好。该 run 到达 global step 216，记录了 tau=64 stale queue metadata、behavior/current log-prob availability、config hash、commit 和主 eval 指标，因此可作为 CASA-v1 的 stale baseline anchor。seed、KL spike count、wall-clock/GPU-hours 和 response clipping 仍作为比较限制记录，但不再触发 rerun。`current_baseline_run` 设置为 `CASA-v1_E000_R001`，下一步推进 E001。
