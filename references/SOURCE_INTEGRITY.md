# Source Integrity / 源文件完整性

## Active Source

`references/CASA_New_Idea_decoupled_revised_final.md` 是当前 active CASA source-of-truth。

```text
workspace_copy_path: references/CASA_New_Idea_decoupled_revised_final.md
sha256: e92d7eb1b788bbb3965d9fe56eaf034b93ff7bdea20c21fba34309ebb26bfca6
role: active source-of-truth
method_name: Counterfactual Alignment for Stale-policy Adaptation
```

规则：

- 不要修改 `references/CASA_New_Idea_decoupled_revised_final.md`。
- 所有 project brief、family 定义、experiment plan、eval schema 和 review checklist 应追溯到该文件。

## Supporting Decomposition / Planning Guide

`references/CASA_complexity_decomposition_checked.md` 是 revised-final CASA 的 experiment planning、method compression 和 implementation staging guide。

```text
workspace_copy_path: references/CASA_complexity_decomposition_checked.md
sha256: 3d0446a7026c4ec2f2cfeaf35b3002baedbaab647b5b9a6810c93582e82d4792
role: supporting decomposition / planning guide
```

它不是 active idea source 的替代品。它用于区分 CASA principle、CASA-minimal、CASA-default、CASA-enhanced、CASA-system 和 paper experiment package。

## Legacy / Superseded Source

`references/CASA_New_Idea_decoupled.md` 是 legacy / superseded source，保留用于 provenance。

```text
workspace_copy_path: references/CASA_New_Idea_decoupled.md
sha256: a8be2ef956b3ccdaa2a3cd3ff249e44234a15bf939a33c63003240634102d2fc
role: legacy / superseded source, retained for provenance
```

该文件不再是 active source-of-truth、current source 或 primary must-read idea。

## Removed Historical Reference

此前初始化文档曾引用 `references/CASA_New_Idea_decoupled.zh_working_copy.md`。当前 repo 中不存在该文件，因此不再声称其被保留。
