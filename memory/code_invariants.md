# CASA 代码不变量

本文件记录深度学习 / RL / CASA 实现中不能被 Codex 随意改变的细节。任何代码改动如果触及这些内容，都必须在 patch review 中逐项检查。

## 1. Behavior policy 与 current policy

- `behavior_logprob` 必须来自生成该 rollout batch 的 behavior policy。
- `current_logprob` 必须来自当前 actor policy。
- 不允许用 current log-prob 覆盖 behavior log-prob。
- 不允许在不同 prompt template、tokenization 或 response mask 下比较 log-ratio。

## 2. Stale drift proxy

- Canonical drift proxy 使用 Huberized K3：`D_B^*(theta)`。
- `D_B^*(theta)` 只作为 fixed-batch behavior-current drift proxy，不等价于最终 task reward。
- Huberized K3 的 positive tail gradient sign 必须正确：梯度权重来自 `exp(clip(r, -c, c)) - 1` 的积分形式，而不是旧 clipped potential 的错误 tail 行为。
- 旧 `exp(clip(r))-r-1` 写法只能作为 legacy caveat 或 ablation，不得作为安全默认。
- token-level drift 和 sequence-level risk modifier 不要混成同一个未命名指标。

## 3. Optimizer displacement

CASA 优先使用 post-optimizer projection：

```text
1. 保存 theta_old
2. 正常 optimizer step 得到 theta_tmp
3. u_0 = theta_tmp - theta_old
4. 计算 u_star
5. theta = theta_old + u_star
```

不允许把裸梯度 `g` 和实际参数位移 `u_0` 混用，尤其是 Adam / AdamW / Adafactor。

## 4. Projection 符号和 budget

CASA 的一阶放大分数是：

```text
m_B(u_0) = d_B^{*T} u_0
```

`a_B` 只能表示 alignment cap。`b_B` 是 absolute drift budget，控制：

```text
d_B^{*T} u_star <= b_B
```

它不严格保证最终 normalized alignment `A_B(u_star) <= a_B`，因为 `A_B` 的 denominator 依赖 `u_star`。

投影形式是：

```text
u_star = u_0 - alpha * M^{-1} d_B^*
```

如果实现改成 gradient-space approximation，必须单独记录理由并审查符号。

## 5. Strict denominator branch

理论和 invariant 使用 strict branch：

```text
if d_B^{*T} u_0 <= b_B:
    alpha = 0
elif H_B > eps_H:
    alpha = (d_B^{*T} u_0 - b_B) / H_B
else:
    alpha = 0
    log denominator_skip
```

其中：

```text
H_B = d_B^{*T} M^{-1} d_B^*
```

实现可以有 numerical guard，但文档里的 theorem / invariant / checklist 必须区分 strict branch 和 denominator guard。必须记录 `casa/denominator_H` 和 `casa/denominator_skip_rate`。

## 6. Fisher-derived metric naming

- 统一写 `Fisher-derived metric` 或 `sqrt-Fisher-derived diagonal metric`。
- 只有 metric source 是 score-gradient second moment 时，才可称为 `diagonal Fisher estimate`。
- 如果使用 actor loss gradient EMA，应称为 `Fisher-like optimizer sensitivity second moment`。
- metric shape 必须与对应 parameter group 对齐。
- metric normalization 和 epsilon 必须记录。

## 7. Layer budget

- Layer local budget is not equivalent to full global projection.
- 如果所有 layers / parameter groups 都被覆盖并使用同一个 cap，local budgets 可通过 Cauchy-Schwarz 给出 global feasibility bound，但可能更保守。
- layer-wise projection 必须独立记录 numerator、`denominator_H`、alpha、coverage、`layer_budget_sum` 和 `global_budget`。

## 8. Omega / log1p / system extensions

- `Omega_B` 和 `log1p` 是 risk modifier / budget controller，不是 CASA core。
- 如果默认实现打开 `Omega_B` 或 `log1p`，也必须写清楚它们不决定 drift direction；约束对象仍是 `d_B^{*T}u`。
- CASA-k 是 amortized / approximate control，不继承 exact per-step fixed-batch projection guarantee。
- multi-version constraints 是 system / appendix extension，不进入第一轮 MVP。

## 9. 训练 / eval 一致性

- train dataset、eval dataset、prompt template、response mask、reward function 不能在同一实验中无记录地变化。
- GSM8K / MATH-500 等 benchmark 的 eval 口径必须固定。
- 如果 baseline 与 candidate 的训练步数、batch size、tau、seed 或 checkpoint 不一致，分析中必须标记。

## 10. 日志字段

CASA 相关日志字段不得随意重命名。canonical 字段至少优先记录：

```text
casa/drift_norm
casa/update_norm
casa/alignment
casa/alignment_cap
casa/projection_alpha
casa/projection_rate
casa/projection_strength
casa/drift_pred_before
casa/drift_pred_after
casa/risk_log1p
casa/metric_mean
casa/metric_max
casa/omega
casa/huber_k3_drift
casa/drift_clip_pos_rate
casa/drift_clip_neg_rate
casa/ratio_mean
casa/ratio_max
casa/denominator_H
casa/denominator_skip_rate
casa/layer_budget_sum
casa/global_budget
```

Legacy aliases `casa/k3_drift`、`casa/fisher_metric_mean` 和 `casa/fisher_metric_max` 只能用于兼容旧日志，不得作为 canonical required fields。

## 11. 随机性与可复现

- 每个 run 必须记录 seed。
- 多 seed 比较必须使用相同 baseline 口径。
- 单 seed 只能产生 hypothesis，不足以 accepted。

## 12. Checkpoint 与 artifact

- 大 checkpoint 不直接普通提交进 Git。
- 每个 run 至少记录 checkpoint 路径、commit、branch、config hash。
- 如果 resume 训练，必须记录 parent run。
