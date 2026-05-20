# CASA-v1：Counterfactual Alignment for Stale-policy Adaptation

## 状态

```text
active
```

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
