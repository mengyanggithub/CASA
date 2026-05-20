# CASA Git 版本管理建议

## 分支模型

```text
main
family/CASA-v1
family/CASA-v2
exp/CASA-v1/E000-baseline
exp/CASA-v1/E001-alignment-diagnostic
exp/CASA-v1/E002-casa-minimal
exp/CASA-v1/E003-casa-default-layer
exp/CASA-v1/E004-risk-controller-ablation
exp/CASA-v1/E005-system-extensions
```

## 规则

- 一个实验 idea = 一个 `exp/` 分支。
- 一个方法大方向 = 一个 `family/` 分支。
- `main` 只接收稳定代码和研究管理文件。
- 失败实验代码不合入 family，但分析结果和失败原因要保留。
- E004/E005 当前为 deferred，不应排在 E000-E003 前。

## Worktree 推荐

```bash
git switch family/CASA-v1
git worktree add ../casa-CASA-v1-E000 -b exp/CASA-v1/E000-baseline
git worktree add ../casa-CASA-v1-E001 -b exp/CASA-v1/E001-alignment-diagnostic
git worktree add ../casa-CASA-v1-E002 -b exp/CASA-v1/E002-casa-minimal
git worktree add ../casa-CASA-v1-E003 -b exp/CASA-v1/E003-casa-default-layer
```

## Commit 规则

```text
docs(plan): add CASA-v1_E001 diagnostic plan
code(exp): implement CCL-001 diagnostic logging
code(exp): implement CCL-002 CASA-minimal projection
code(exp): implement CCL-003 CASA-default layer
docs(review): add patch review for CCL-002
results(run): add manual result CASA-v1_E002_R001
analysis(run): analyze CASA-v1_E002_R001
docs(decision): update CASA-v1 decision after E002
```

## Tag 规则

```text
baseline/CASA-v1-start
baseline/CASA-v1/E000_R001
best/CASA-v1/E003_R003
freeze/CASA-v1/2026-05-19
```

## 不建议普通提交的文件

```text
checkpoints/
outputs/
runs/
wandb/
tensorboard/
*.pt
*.pth
*.ckpt
*.safetensors
*.npy
*.npz
*.log
```

大文件需要 Git LFS 或外部 artifact store。
