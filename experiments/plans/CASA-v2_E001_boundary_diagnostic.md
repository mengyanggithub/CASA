# CASA-v2_E001: Sequence IS Boundary Diagnostic, No Projection

## 状态

```text
needs_code_change
```

## 目的

只实现 CASA-v2 boundary diagnostic logging，不启用 projection，不改变 actor update。E001 用来验证 sequence-level IS boundary violation 是否比 CASA-v1 raw drift 更接近 high-staleness instability。

## Hypothesis

在 stale batch 上，sequence-level IS boundary violation：

```text
z_i = sum_t [log pi_theta(a_i,t | h_i,t) - log pi_b(a_i,t | h_i,t)]
V_B = (1 / 2m) sum_i ([z_i - u]_+^2 + [ell - z_i]_+^2)
```

以及 diagnostic score：

```text
d_B^T u_0
```

能解释或预测 KL spike、grad norm spike、entropy spike、response_length clip 或 validation dip。

## 需要代码改动

预计下一条代码改动：

```text
CCL-006
```

本初始化不创建 CCL-006；真正改训练代码时再更新 `memory/code_change_log.md` 和 patch review。

## 实现范围

允许：

- 新增 sequence log-ratio `z_i` 统计；
- 新增 boundary violation potential `V_B` 统计；
- 新增 upper/lower violation rate；
- 新增 diagnostic-only `d_B^T u_0` 或可审查的 update proxy；
- 新增 launch wrapper / config flag，默认关闭；
- 添加单元测试和 patch review。

不允许：

- 启用 CASA-v2 projection；
- 修改 actor loss、reward、advantage、eval、optimizer 语义；
- 复用 CASA-v1 raw drift projection 作为训练规则；
- 引入 Fisher、risk-adaptive budget、CASA-k、multi-version active set。

## 必需日志字段

建议 canonical 字段：

```text
casa_v2/seq_log_ratio_mean
casa_v2/seq_log_ratio_max
casa_v2/seq_log_ratio_min
casa_v2/boundary_violation
casa_v2/boundary_violation_rate
casa_v2/upper_violation_rate
casa_v2/lower_violation_rate
casa_v2/boundary_amp_before
casa_v2/boundary_grad_norm
casa_v2/update_proxy_norm
casa_v2/is_bound_lower
casa_v2/is_bound_upper
```

如果计算真实 post-optimizer `u_0` 成本过高，E001 可以先记录 lr-scaled actor update proxy，但必须在日志和 review 中注明它不是 AdamW exact displacement，不能用于 E002 safety claim。

## 手动运行要求

至少两个 regime：

```text
tau16: do-no-harm / low-staleness negative control
tau64: high-staleness premise check
```

运行时：

- `use_casa=false`；
- `use_casa_v2_diagnostics=true`；
- `casa_v2_apply_projection=false`；
- 保留 behavior `rollout_log_probs`；
- 不改变 baseline config。

## 分析重点

- boundary violation rate 是否在 high-staleness regime 明显更高；
- `boundary_amp_before` 是否和后续 KL / grad / entropy spike 相关；
- sequence boundary 是否比 CASA-v1 raw drift 更少误伤正常 learning drift；
- diagnostic overhead 是否可接受；
- tau16 是否保持 do-no-harm。

## 可能结论

- `accepted`：boundary diagnostic 与 instability 有可解释关系，可进入 E002 projection MVP。
- `inconclusive`：日志噪声大、run 不完整、baseline 不可比或只跑了单一 low-staleness regime。
- `rejected`：boundary violation 与 instability 基本无关，不应实现 projection。
