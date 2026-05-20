# CASA revised-final re-initialization audit

生成日期：2026-05-19

## 总体结论

工作区已按 revised-final CASA idea 重新初始化为：

```text
Active source = references/CASA_New_Idea_decoupled_revised_final.md
Planning guide = references/CASA_complexity_decomposition_checked.md
Legacy source = references/CASA_New_Idea_decoupled.md
```

实验尚未开始。此次只调整 initialization / docs / registry / memory / plan / schema 类文件，不启动训练，不修改真实训练代码，不创建实验结果。

## Source Integrity

| Role | Path | SHA256 |
|---|---|---|
| active source-of-truth | `references/CASA_New_Idea_decoupled_revised_final.md` | `e92d7eb1b788bbb3965d9fe56eaf034b93ff7bdea20c21fba34309ebb26bfca6` |
| supporting decomposition / planning guide | `references/CASA_complexity_decomposition_checked.md` | `3d0446a7026c4ec2f2cfeaf35b3002baedbaab647b5b9a6810c93582e82d4792` |
| legacy / superseded provenance | `references/CASA_New_Idea_decoupled.md` | `a8be2ef956b3ccdaa2a3cd3ff249e44234a15bf939a33c63003240634102d2fc` |

`references/CASA_New_Idea_decoupled.zh_working_copy.md` 当前不存在，因此不再作为保留文件引用。

## Revised Method Layering

工作区统一采用以下层级：

```text
CASA principle = update-level stale drift alignment control
CASA-minimal = fixed-batch drift + half-space projection
CASA-default = Huberized K3 + sqrt-Fisher-derived metric + risk-adaptive budget + post-optimizer CASA-layer
CASA-enhanced = Omega_B + log1p + layer budget allocation + CASA-full oracle / ablations
CASA-system = CASA-k + multi-version + active-set top-k
```

## Planned Ladder

```text
CASA-v1_E000 = baseline reconstruction / baseline anchoring
CASA-v1_E001 = staleness alignment diagnostic, no projection
CASA-v1_E002 = CASA-minimal projection smoke / proof-of-concept
CASA-v1_E003 = CASA-default layer MVP
CASA-v1_E004 = enhanced risk controller ablation, deferred
CASA-v1_E005 = system extensions / appendix, deferred
```

## 关键修正

- 不再把旧 source 称为 active source-of-truth。
- 不再引用不存在的 `zh_working_copy`。
- 不再把 E002 写成包含 Fisher-derived metric、adaptive budget、Omega_B、CASA-k 或 multi-version 的第一轮默认 CASA-layer。
- `casa/huber_k3_drift`、`casa/metric_mean`、`casa/metric_max` 成为 canonical 字段；旧字段只作为 legacy alias。
- projection 文档统一使用 strict denominator branch，并单独记录 numerical guard。
- CASA-k 和 multi-version 被放入 system / appendix deferred 阶段。

## 最终建议

当前最合理下一步仍是用户手动执行或补齐 `CASA-v1_E000` baseline anchoring。不要在 baseline 和 E001 diagnostic 尚未完成前实现 default / enhanced / system 层。
