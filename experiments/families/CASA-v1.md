# CASA-v1：Counterfactual Alignment for Stale-policy Adaptation

## 状态

```text
frozen
```

```text
frozen_reason: operational freeze after clearly negative result on the only available seed; resource limits prevent extra seeds; not a multi-seed statistical refutation
frozen_date: 2026-06-18
frozen_decision: D011
```

冻结含义：在当前设置（tau=16、Qwen2.5-Math-7B、GSM8K→MATH-500、GRPO）和当前单一 seed 下，CASA-minimal projection 明显负向，继续投入的预期价值不足，因此停止该路线。这**不是**多 seed 统计证伪，也**不**自动开启 CASA-v2。核心假设标记为 `contradicted_on_observed_run`（CASA-minimal 稳定性收益）或 `inconclusive`（E001 alignment 前提、E003 default layer，均未运行）。

详见 `reports/milestones/CASA-v1_single_seed_negative_retrospective.md` 和 `analysis/comparisons/CASA-v1_E000_E003_single_seed_summary.md`。

## Sources

```text
active_source: references/CASA_New_Idea_decoupled_revised_final.md
decomposition_guide: references/CASA_complexity_decomposition_checked.md
legacy_source: references/CASA_New_Idea_decoupled.md
```

## 方法线定义

CASA-v1 的核心是：控制 proposed actor update 是否在 fixed stale batch 上继续放大 behavior-current drift。

核心对象：

```text
D_B^*(theta)
d_B^* = grad_theta D_B^*(theta)
m_B(u_0) = d_B^{*T} u_0
d_B^{*T} u <= b_B
minimal projection
```

CASA-v1 不是 sample filtering、KL penalty 或 blanket damping。

## 分层定义

```text
CASA principle = update-level stale drift alignment control
CASA-minimal = fixed-batch drift + half-space projection
CASA-default = Huberized K3 + sqrt-Fisher-derived metric + risk-adaptive budget + post-optimizer CASA-layer
CASA-enhanced = Omega_B + log1p + layer budget allocation + CASA-full oracle / ablations
CASA-system = CASA-k + multi-version + active-set top-k
```

## 核心假设

```text
如果 m_B(u_0)=d_B^{*T}u_0 超过 b_B，当前 update 会在一阶近似下继续放大 stale drift。
```

如果这种 alignment 与 KL spike / ratio tail / validation dip 有统计关系，则可以通过约束该 alignment 来提升 high-staleness 训练稳定性。

## 当前阶段

```text
phase: revised-final-initialized
```

阶段顺序：

1. `CASA-v1_E000`：baseline reconstruction；
2. `CASA-v1_E001`：staleness alignment diagnostic, no projection；
3. `CASA-v1_E002`：CASA-minimal projection smoke；
4. `CASA-v1_E003`：CASA-default layer MVP。

Deferred：

- `CASA-v1_E004`：enhanced risk controller ablation；
- `CASA-v1_E005`：system extensions / appendix。

## 暂不进入 MVP 的扩展

- CASA-k；
- multi-version active-set projection；
- full tau sweep；
- large cross-domain generalization。

这些在 E001/E002/E003 有正向结果后再规划。

## Family 冻结条件

出现任一情况时，应考虑冻结 CASA-v1 或开启 CASA-v2：

- alignment diagnostic 反复显示 `m_B(u_0)` 与不稳定性无关；
- CASA projection 在多 seed 下稳定降低主性能且没有稳定性收益；
- 关键指标依赖错误 eval 口径；
- 代码改动无法从失败 patch 中隔离；
- 新机制不再是 counterfactual alignment，而是完全不同方法。

## 冻结结论（2026-06-18，D011）

CASA-v1 已在 `frozen` 状态。实际触发的不是上面任何一条的多 seed 版本，而是 **资源受限下的单 seed 明显负结果**：

- E002 CASA-minimal projection 在 tau=16 单 seed 上明显负向（budget=0 全面坍塌、budget=0.05 全程净负，且在 KL / grad_norm / ppo_kl 上比 baseline 和 projection-off control 更差）；
- 机制本身（strict half-space projection、`drift_pred_after ≤ b_B`、denominator 自洽）正确，因此负结果不是实现 bug；
- E001（alignment 诊断）和 E003（default layer）从未运行，因此核心 alignment 前提和 default-layer 假设是 `inconclusive`，未被证伪；
- 当前无资源跑更多 seed，因此不声称多 seed 统计证伪。

### 可选的未来 revalidation（deferred，不进入 active queue）

仅当未来资源充足时可考虑，且必须按多 seed 标准执行；当前 **不排期、不创建 run、不开 CASA-v2**：

- 多 seed 复核单 seed 负结果；
- 先补 E001 alignment 诊断，验证 CASA 核心前提是否成立；
- 在更高 staleness（baseline 本身会崩的区间）测 CASA，因为 tau=16 baseline 已稳定、缺乏 CASA 发挥空间。
