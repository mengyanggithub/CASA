# CASA-v2: Boundary Alignment for Stale-policy Adaptation

## 状态

```text
active
```

```text
created_date: 2026-07-05
parent_family: CASA-v1
parent_tag: freeze/CASA-v1-single-seed-negative
parent_commit: 5d3b2ff14fc4bab3de13a15bfa304232655805ac
source_file: references/CASA_v2.md
```

CASA-v2 从 `freeze/CASA-v1-single-seed-negative` 开始，不直接继承 CASA-v1 的失败 projection 作为默认训练规则。可继承的是 stale rollout 基础设施、manual-run provenance、diagnostic 工程经验和 CASA-v1 的失败分析结论。

## 方法线定义

CASA-v2 的核心是：

```text
Boundary Alignment for Stale-policy Adaptation
```

它不再控制普通 fixed-batch behavior-current drift，而是只控制已经越过 sequence-level IS boundary 的 violation growth。

核心对象：

```text
z_i(theta) = sum_t [log pi_theta(a_i,t | h_i,t) - log pi_b(a_i,t | h_i,t)]
V_B(theta) = (1 / 2m) sum_i ([z_i - u]_+^2 + [ell - z_i]_+^2)
d_B = grad_theta V_B(theta)
a_B(u_0) = d_B^T u_0
safe half-space: d_B^T u <= 0
```

CASA-v2 的问题不是：

```text
这一步是否让 current policy 离 behavior policy 更远？
```

而是：

```text
这一步是否让已经越界的 sequence IS ratio 更越界？
```

## 与 CASA-v1 的差异

| 维度 | CASA-v1 | CASA-v2 |
|---|---|---|
| 控制对象 | fixed-batch behavior-current drift | sequence IS boundary violation |
| 是否干预 in-bound drift | 会 | 不会 |
| 触发信号 | d_B^T u_0 > budget | d_B^T u_0 > 0，且 d_B 只来自越界 sequence |
| 主几何 | Euclidean / planned Fisher | Euclidean only |
| budget | fixed / risk-adaptive | no budget; zero first-order violation growth |
| 复杂组件 | Fisher、risk budget、layer | 不进入主方法 |

## 初始化实验阶梯

```text
CASA-v2_E000 = baseline anchor / inherited stale baseline check
CASA-v2_E001 = sequence IS boundary diagnostic, logging-only, no projection
CASA-v2_E002 = boundary projection MVP
```

第一轮不进入：

```text
Fisher projection
Huberized boundary potential
periodic projection
multi-version active-set
CASA-k
controller stack
```

## 继承清单

可以继承：

- CCL-000 stale rollout FIFO queue 和 behavior-logprob provenance 基础设施；
- CCL-004 manual run launch-script provenance tracking；
- E001 diagnostic 工程模式：只记录日志、不改变训练行为；
- E002 的 post-optimizer delta / strict denominator branch 工程经验；
- `memory/code_invariants.md` 中 behavior/current log-prob、post-optimizer delta、strict branch、eval 口径和 seed 规则。

不得直接继承为默认训练规则：

- CASA-v1 always-on / zero-budget raw drift projection；
- CASA-v1 CASA-minimal Euclidean drift projection 作为 standalone default；
- 任何会把普通 learning drift 当作 harmful drift 的触发规则。

## 成功标准

tau16 do-no-harm：

- CASA-v2 不应明显降低 eval last / eval best；
- 不应增加 grad norm / PPO KL / entropy spike；
- projection rate 不应在健康 tau16 训练中过高。

tau64 或更高 staleness：

- boundary violation rate / V_B 或后续增长应下降；
- KL / grad / entropy spike 至少一类改善；
- eval 不应显著低于 baseline。

## 证伪标准

以下任一情况成立，CASA-v2 主假设应转为 rejected 或 needs_ablation：

- tau16 上 projection rate 高且 eval 明显下降；
- tau64 上 V_B 被压低但 KL / grad / entropy spike 不下降；
- 收益来自整体 update norm 下降而非方向性 boundary projection；
- scalar damping 表现相同或更好；
- d_B^T u_0 与后续 instability 没有关联；
- projection 删除的分量与 task-useful actor update 高度重合。
