# Handoff: 修复 CASA-minimal projection 在 FSDP 下静默 no-op (E002 阻塞项)

## 你的任务
你在带 GPU 的训练环境。前一轮分析发现:CASA-v1 E002（CASA-minimal projection）的 run
配置是 `use_casa=true, casa_apply_projection=true`，但投影**在每一步都没有触发**——它是个静默
no-op，实测更新规则和 E000 baseline 逐 step 完全一样。请定位根因、修好让投影真正生效、加一个
防止静默回归的护栏、补一个端到端测试，然后重跑 E002 smoke 并对照 plan 的成功标准验收。

- Repo root: `/mnt/bn/sophon-exp-hl/exp/yangmeng/RL-code/CASA-E000-E003-codeprep`
- Branch: `exp/CASA-v1/E000-E003-codeprep`
- Plan: `experiments/plans/CASA-v1_E002_casa_minimal_projection.md`

## Step 1 — 先自己复现/确认症状（别盲信本文）
```bash
python3 - <<'PY'
import pandas as pd
for d in ['CASA-v1_E002_R001','CASA-v1_E002_R002']:
    df=pd.read_csv(f'results/manual_runs/{d}/training_metrics.csv')
    print('==',d)
    for c in ['casa/drift_norm','casa/projection_alpha','casa/projection_rate',
              'casa/drift_pred_before','casa/drift_pred_after','casa/denominator_H',
              'casa/huber_k3_drift','casa/update_norm']:
        s=df[c].dropna(); print(f'  {c:28s} nonzero={int((s!=0).sum())}/{len(s)} max={s.max():.4g}')
PY
```
预期（即 bug 指纹）：`drift_norm / projection_alpha / projection_rate / drift_pred_before /
drift_pred_after / denominator_H` 全程恒为 0，而 `huber_k3_drift`（mean≈11）与 `update_norm`
（≈0.01）非零。drift 标量很大、参数位移非零、但 drift 梯度范数为 0 —— 说明投影器收到的
`drift_grads` 全是 None。

## Step 2 — 根因
文件：`verl_sql/verl/workers/actor/dp_actor.py`
- `_compute_casa_drift_grads`（约 L155-173）执行：
  `drift_grads = torch.autograd.grad(drift_objective, params, retain_graph=True, allow_unused=True)`
  其中 `params = [p for p in self.actor_module.parameters() if p.requires_grad]`（约 L576 设置）。
- actor 是 FSDP1 包装（config `strategy: fsdp`；`FullyShardedDataParallel`，`use_orig_params`
  默认 False —— 见 `fsdp_workers.py` 约 L523/L533，`config/engine.py` 约 L172）。FSDP1 且
  `use_orig_params=False` 时，`module.parameters()` 返回的是**分片后的 FlatParameter**，它们并不是
  drift 目标所连的 autograd 计算图叶子（图连的是 forward 期间临时 all-gather 出的非分片视图）。于是
  `torch.autograd.grad(..., allow_unused=True)` 对每个参数**静默返回 None**（被 `allow_unused=True` 掩盖）。
- 全 None → 在 `project_parameter_delta_euclidean`（`trainer/ppo/casa_diagnostics.py` 约 L108-208）里
  `drift_sq=0, dot=0, denominator_h=0` → `drift_pred_before=0` → 不超过 budget(=0) → `alpha=0`,
  `projection_rate=0` → 真正改参数的 `if projection_rate>0` 分支（约 L173）永不进入。
- 同一个 bug 也存在于 E001 诊断路径 `_compute_casa_diagnostic_metrics`（约 L104-153，同样用
  `torch.autograd.grad` 对 flat params 求导）。

**修之前先在 runtime 确认机制**：在 `_compute_casa_drift_grads` 里临时打印 `drift_grads` 中 None 的个数、
`fsdp_version(self.actor_module)`、`self.use_orig_params`。预期：全 None、fsdp_version=1、use_orig_params=False。
（注意 `fsdp_workers.py` 约 L656 对 world_size==1 的 FSDP1 有特殊分支，若是单卡 smoke 行为可能不同，务必实测。）

## Step 3 — 修复（选一个，按推荐顺序评估）

约束：E002 的核心几何（strict branch、闭式 alpha、Euclidean 投影、budget=0）是对的，**不要改 closed-form
数学**。要修的只是“drift 梯度如何从 FSDP 模型里正确取出并对齐到参数”。修复必须保证：投影削掉的方向
`g_drift` 与最终写回参数位移的 `param.detach()-old_param` 在**同一参数空间**（分片或非分片，二者必须一致）。

### 方案 A（首选）：`use_orig_params=True`
把 actor 的 `fsdp_config.use_orig_params` 设为 true（E002 run 的 config，以及 `fsdp_workers.py`
建 FSDP 时的传参确认生效）。此时 `module.parameters()` 暴露原始（非 flat）参数，`torch.autograd.grad`
能正确返回每个参数的梯度。
- 校验：写回投影时用的 `old_params` / `param` 必须取自同一组 `casa_params`（已是这样，L576/L718），
  确保 delta 和 drift_grad 形状一致。
- 风险/代价：改变 FSDP 内存/性能特征；需确认不破坏现有 baseline（E000）数值。**这是改动面最小、最干净的方案。**

### 方案 B：用 backward + `.grad` 取 drift 梯度，绕开 autograd.grad
不调用 `torch.autograd.grad`，改为：
1) `self.actor_optimizer.zero_grad(set_to_none=True)`；
2) `drift_objective.backward(retain_graph=True)` —— 让 FSDP 的 reduce-scatter hook 正常把**分片** drift
   梯度填进 `param.grad`；
3) 把每个 `p.grad.detach().clone()` 收集为 `drift_grads`（分片空间）；
4) 再 `zero_grad`，跑正常的 policy-loss backward。
关键：此时 drift_grads 是**分片梯度**，投影里的 `delta=param.detach()-old_param` 也在分片空间（FSDP1
的 `.data` 是分片的），二者天然对齐。无需 all-gather。`project_parameter_delta_euclidean` 里
已有的 `all_reduce_fn` 会把分片 sum 聚成全局标量 —— 检查这一步对“分片梯度 · 分片 delta”仍语义正确
（点积 = 各分片点积之和，正确）。
- 代价：多一次 drift 反传（plan 允许 throughput regression 可接受，但要量化）。

### 方案 C：FSDP2 / `summon_full_params`
若环境用 FSDP2（`apply_fsdp2`，`FSDPModule`），在 `summon_full_params` 上下文内取 autograd.grad，
或用 FSDP2 的 per-param 接口。仅当现网确实是 FSDP2 时考虑。

**优先 A**；A 若引入不可接受的内存/性能或数值回归，退 B。无论哪种，drift_grad 与 param-delta 必须同空间。

## Step 4 — 加护栏（必须，防止再次静默 no-op）
在 `dp_actor.py` 的投影应用处（约 L721-731，`project_parameter_delta_euclidean` 返回后）加断言式日志：
```python
# CASA self-check: projection must not be a silent no-op
if apply_casa_projection:
    dn = projection_metrics["casa/drift_norm"]
    hk = micro_batch_metrics.get("casa/huber_k3_drift", 0.0)  # 或从聚合处取
    if dn == 0.0 and hk > 1e-6:
        raise RuntimeError(
            f"CASA projection no-op: drift_norm=0 but huber_k3_drift={hk:.4g}. "
            "drift grads are all None — FSDP param/grad space mismatch (see E002 handoff)."
        )
```
- 这条断言专门 catch 本 bug 的指纹（drift 标量>0 但 drift_norm=0）。
- 同时在 `casa_diagnostics.py:project_parameter_delta_euclidean` 入口加一个轻量检查：若
  `all(g is None for g in drift_grads)` 且 `params` 非空，记一个显式 warning 字段
  `casa/drift_grads_all_none=1`，方便日志里一眼看到。

## Step 5 — 端到端测试（现有单测抓不到这个 bug）
现状：`verl_sql/tests/casa/test_casa_projection.py` 用 `torch.nn.Parameter(torch.tensor([...]))`
玩具张量 + 手写 drift_grads，**完全绕开 FSDP 的 autograd.grad 路径**，所以闭式解数学一直绿、却测不到梯度供给断链。
新增一个测试（可放 `tests/casa/test_casa_drift_grads_fsdp.py`）：
- 构造一个**真实小 `nn.Module`**（哪怕 2 层 Linear），按现网同样方式 FSDP 包装（同 `use_orig_params` 设置）；
- 跑一次 `_compute_casa_drift_grads`（或等价路径），**断言 `drift_norm > 0`**、至少一个 `drift_grad is not None`；
- 若分布式不便，至少加单进程 FSDP（world_size=1）变体覆盖参数空间对齐逻辑。
- 目标：让“drift 梯度全 None”这种回归在 CI 里 fail，而不是训练里静默。

## Step 6 — 重跑 E002 smoke 并验收
脚本参考：`verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_casa_minimal_tau16.sh`
（仓库里已有 casa_minimal tau16/tau64 脚本）。先短跑（几十 step）确认投影触发，再决定是否全长跑。

按 E002 plan 的成功标准逐条核对（**不要只看 accuracy**）：
1. 存在 projection step：`casa/projection_rate > 0` 的 step 占比 > 0（理想上在高 drift step 触发）。
2. **符号自洽**：触发投影的 step 上 `casa/drift_pred_after < casa/drift_pred_before`，且
   `drift_pred_after <= b_B`(=casa_budget=0)。
3. strict branch / denominator 自洽：`denominator_H >= 0`；`denominator_skip_rate` 仅在
   `H_B <= eps_H` 时 >0；`alpha = (dot - b)/H_B` 数值对得上。
4. 稳定性不恶化：`actor/ppo_kl`、`rollout_corr/kl` 的尾部（max/p95）相对 E000 同 tau 不变差；
   KL spike 计数不增加（理想是下降）。
5. main eval（MATH-500 acc）不显著下降。
6. throughput / wall-clock regression 量化并可接受（记录 drift 反传带来的开销）。
7. 不违反 `memory/code_invariants.md`（若存在，先读）。

Stop condition（plan 原文）：若投影日志仍缺失、符号无法验证、strict branch 缺失、或
`drift_pred_after` 不降反升 → 标记 `needs_code_change`，**不要进 E003**。

## Step 7 — 打包修正（顺手修，独立于代码 bug）
打包脚本有两个已知问题，重跑前一并修：
1. **R002 那一对 config.yaml 贴反了**：`CASA-v1_E000_R002/config.yaml` 写成了 `use_casa:true`
   （但其 CSV 是 105 列纯 baseline），`CASA-v1_E002_R002/config.yaml` 写成 `use_casa:false`
   （但其 CSV 是 122 列 CASA run）。CSV / metrics.json 内部自洽，只是 config 文件张冠李戴。
2. **metrics.json 的 `casa/*` 聚合块是占位/复用值**：E000_R002（无 casa 列）也带了一整块 casa 指标，
   且与 E002_R002 逐字节相同，`ratio_max=148.413…=exp(5.0)` 是 clip 天花板而非测量值。
   修聚合脚本：缺失字段留 `null`，不要复用上一个 run 的值；casa 聚合应从该 run 自己的 CSV 算。

## 交付物
- 代码 diff（dp_actor.py 修复 + 护栏；必要时 fsdp_workers/config；casa_diagnostics 的 warning 字段）。
- 新增端到端测试 + 运行结果。
- E002 重跑 smoke 的 `training_metrics.csv` 摘要 + 上面 7 条验收逐条结论。
- 一句话结论：E002 是否达到 `accepted`（投影机制自洽、可进 E003）还是仍 `needs_code_change`。

## 不要做
- 不改 strict-branch / 闭式 alpha / Euclidean 投影的数学。
- 不在 E002 引入 E003 的内容（sqrt-Fisher metric、risk-adaptive budget、Omega、layer budget）。
- 不为了让 acc 变好而调参——E002 是机制冒烟测试，不是性能实验。

