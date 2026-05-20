# CASA Regression Checklist

每次 Codex 改代码或分析结果前，至少检查以下风险。

## 1. 数据与 eval 口径

- train / eval dataset 是否改变；
- prompt template 是否改变；
- response mask 是否改变；
- reward function 是否改变；
- eval script 是否与 baseline 一致。

## 2. Log-prob 语义

- behavior log-prob 是否来自 rollout policy；
- current log-prob 是否来自当前 actor；
- log-ratio 是否按相同 token mask 计算；
- 是否存在 padding token 干扰。

## 3. Drift proxy

- canonical drift 是否使用 Huberized K3；
- Huberized K3 positive tail gradient sign 是否正确；
- 旧 clipped drift 是否只作为 ablation / legacy caveat；
- `casa/huber_k3_drift` 是否记录；
- ratio mean / max 和 clip pos / neg rate 是否记录。

## 4. Optimizer / projection

- `u_0` 是否是真实 post-optimizer proposed displacement；
- Adam / AdamW weight decay 顺序是否清楚；
- `m_B(u_0)=d_B^{*T}u_0` 是否按正确符号计算；
- `a_B` 是否只表示 alignment cap；
- `b_B` 是否作为 absolute drift budget；
- projection 后 optimizer state 是否仍可解释；
- projection_strength 是否异常大。

## 5. Strict denominator branch

- 是否使用 strict branch，而不是把理论闭式解写成 denominator-plus-epsilon；
- 是否记录 `casa/denominator_H`；
- 是否记录 `casa/denominator_skip_rate`；
- denominator skip 时是否 `alpha=0` 并有日志。

## 6. Fisher-derived metric

- metric source 是否明确；
- score-gradient second moment 才可称 diagonal Fisher estimate；
- actor loss gradient EMA 应称 Fisher-like optimizer sensitivity second moment；
- metric 是否按参数组 / layer 对齐；
- normalization 和 epsilon 是否记录。

## 7. Layer budget

- layer local budget 是否没有被写成 full global projection 等价物；
- layer coverage 是否完整；
- `casa/layer_budget_sum` 和 `casa/global_budget` 是否记录。

## 8. Enhanced / system boundary

- `Omega_B` 和 `log1p` 是否只作为 risk modifier / budget controller；
- 它们是否没有改变 drift direction；
- CASA-k / multi-version 是否仍为 deferred system extension；
- E002 是否没有混入 default / enhanced / system 组件。

## 9. 指标和日志

- CASA 必需日志字段是否完整；
- 指标是否被重命名；
- wandb / tensorboard 记录是否可追踪；
- run id、commit、config 是否匹配。

## 10. 可复现性

- seed 是否记录；
- checkpoint / resume 是否记录；
- branch / commit 是否记录；
- code change id 是否记录。

如果任一关键项无法确认，分析结论不得超过 `inconclusive`。
