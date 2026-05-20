# CASA 项目简报

## 当前项目状态

这是按 revised-final idea 重新初始化后的 CASA active 工作区。

当前 active family：

```text
CASA-v1
```

CASA-v1：

```text
Counterfactual Alignment for Stale-policy Adaptation
```

Active source-of-truth：

```text
references/CASA_New_Idea_decoupled_revised_final.md
```

Supporting decomposition / planning guide：

```text
references/CASA_complexity_decomposition_checked.md
```

## 核心目标

把异步 / stale LLM RL 中的稳定性问题，从“样本要不要过滤”推进到：

```text
当前 proposed actor update 是否在 fixed stale batch 上继续放大 behavior-current drift？
```

CASA-v1 不做 sample filtering、blanket damping 或 KL penalty 替代品；它控制当前 actor update 对 fixed-batch stale drift proxy 的一阶影响。

## CASA Principle

CASA principle 是 update-level stale drift alignment control：

```text
fixed-batch drift proxy D_B^*(theta)
drift direction d_B^* = grad_theta D_B^*(theta)
amplification score m_B(u_0) = d_B^{*T} u_0
safe half-space d_B^{*T} u <= b_B
minimal projection
```

`a_B` 只表示 alignment cap。`b_B` 是基于原始 proposed update `u_0` 定义的 absolute drift budget：

```text
b_B controls d_B^{*T} u_star <= b_B.
It does not strictly guarantee final normalized alignment A_B(u_star) <= a_B, because the denominator of A_B depends on u_star.
```

## 方法分层

```text
CASA principle = update-level stale drift alignment control
CASA-minimal = fixed-batch drift + half-space projection
CASA-default = Huberized K3 + sqrt-Fisher-derived metric + risk-adaptive budget + post-optimizer CASA-layer
CASA-enhanced = Omega_B + log1p + layer budget allocation + CASA-full oracle / ablations
CASA-system = CASA-k + multi-version + active-set top-k
```

`Omega_B` 和 `log1p` 是 risk modifier / budget controller，不决定 drift direction。约束对象仍是 `d_B^{*T}u`。

## 当前优先路线

这次 revised-final 初始化后的顺序必须是：

```text
E000: baseline reconstruction / baseline anchoring
E001: staleness alignment diagnostic, no projection
E002: CASA-minimal projection smoke / proof-of-concept
E003: CASA-default layer MVP
```

不要直接跳到 full default CASA-layer。先固定 baseline 和指标口径，再验证 alignment 诊断是否有价值，再验证 minimal projection 机制，最后实现 default layer。

## 初始主实验设置

- Model：Qwen2.5-Math-7B；如果环境受限，可先用 1.5B / 3B sanity check。
- Train：GSM8K。
- Eval：MATH-500。
- RL algorithm：GRPO 或 PPO-style actor update。
- 主要 staleness：tau = 64。
- 初始 seeds：MVP 先用 3 个；如果 signal 正向，再扩大到至少 5 个。

## 主要对比对象

1. synchronous 或 low-staleness upper bound；
2. stale baseline；
3. scalar KL penalty；
4. scalar gradient damping；
5. parameter-wise damping baseline；
6. rollout correction baseline，例如 K3-RS、Geo-RS、Token-TIS 或 Seq-Mask-TIS；
7. GAC-style gradient alignment baseline；
8. CASA-minimal；
9. CASA-default layer；
10. 如果成本允许，再做 CASA-full oracle。

## 第一轮非目标

- 在 baseline 和 diagnostic 没有固定前，不做 default / enhanced / system 层。
- 在 E002 minimal 没有验证 projection 机制前，不做 E003 default layer。
- 在 single / top-1 behavior version 没验证前，不实现 multi-version active-set projection。
- 不把 CASA-k 放入第一轮 MVP；它是 amortized / approximate system extension。
- 在 tau=64 MVP 诊断没有正向 signal 前，不跑完整 tau sweep。
- 不把失败实验代码合入稳定 family branch。
- 不把单个 lucky seed 当作成功。
