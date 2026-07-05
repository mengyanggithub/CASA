# CASA-v2_E002: Boundary Projection MVP

## 状态

```text
planned
```

## 前置条件

必须先完成或明确：

```text
CASA-v2_E000 baseline anchor
CASA-v2_E001 boundary diagnostic
```

如果 E001 没有显示 `V_B` / `d_B^T u_0` 与 instability 存在可解释关系，不进入 E002。

## Hypothesis

CASA-v2 boundary projection 只移除会继续扩大已越界 sequence IS boundary violation 的 update 分量，因此相比 CASA-v1 raw drift projection 更少误伤正常 learning drift。

## 需要代码改动

预计下一条 projection 代码改动：

```text
CCL-007
```

本初始化不创建 CCL-007；真正改训练代码时再更新 `memory/code_change_log.md` 和 patch review。

## 实现范围

最小可运行 CASA-v2：

- sequence log-ratio `z_i`；
- squared hinge boundary violation `V_B`；
- `d_B = grad_theta V_B`；
- post-optimizer proposed delta `u_0`；
- Euclidean strict-branch projection；
- no Fisher metric；
- no adaptive budget；
- no layer-wise controller；
- no CASA-k；
- no multi-version active set。

## Projection invariant

```text
if d_B^T u_0 <= 0:
    alpha = 0
elif H > eps_H:
    alpha = (d_B^T u_0) / H
else:
    alpha = 0
    log denominator_skip
```

其中：

```text
H = d_B^T d_B
u_star = u_0 - alpha * d_B
```

必须记录 projection 前后：

```text
d_B^T u_0
d_B^T u_star
```

## 必需日志字段

```text
casa_v2/boundary_violation
casa_v2/boundary_violation_rate
casa_v2/boundary_amp_before
casa_v2/boundary_amp_after
casa_v2/projection_alpha
casa_v2/projection_rate
casa_v2/projection_strength
casa_v2/denominator_H
casa_v2/denominator_skip_rate
casa_v2/update_norm
casa_v2/boundary_grad_norm
```

## 对比对象

最低要求：

1. `CASA-v2_E000` baseline；
2. `CASA-v2_E001` diagnostic-only run；
3. CASA-v1 raw drift projection negative control；
4. CASA-v2 boundary projection MVP。

## 成功标准

tau16 do-no-harm：

- eval last / best 不明显低于 baseline；
- grad norm / PPO KL / entropy spike 不增加；
- projection rate 不应在健康训练中过高。

tau64 stability gain：

- boundary violation 或后续增长下降；
- KL / grad / entropy spike 至少一类下降；
- eval 不显著低于 baseline；
- throughput / memory regression 可接受。

## Stop condition

以下任一情况成立，E002 应标记为 `rejected` 或 `needs_ablation`：

- tau16 上 projection rate 高且 eval 明显下降；
- tau64 上只降低 `V_B`，但 KL / grad / entropy 不改善；
- scalar damping 相同或更好；
- projection 删除的分量显著伤害 task learning；
- behavior/current log-prob 来源或 sequence mask 语义不可信。
