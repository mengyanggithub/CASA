# CASA 已知失败模式

## FM001：没有 baseline anchoring 就实现 CASA

症状：CASA 结果看似变化，但无法判断来自 projection、baseline 波动、config 改动还是 eval 口径变化。

应对：先完成 `CASA-v1_E000`。

## FM002：behavior log-prob 与 current log-prob 混淆

症状：log-ratio、drift proxy、alignment 全部失真。

应对：在 patch review 中强制检查 behavior/current 来源、shape、mask、tokenization。

## FM003：post-optimizer projection 符号错误

症状：`drift_pred_after` 不降反升，或者 projection 后训练异常停滞。

应对：用小模型 / toy 参数做 sanity check；记录 before/after drift。

## FM004：Huberized K3 实现退回旧 clipped drift

症状：positive tail 梯度方向异常，alignment 与 ratio tail 关系失真。

应对：检查 `D_B^*` 的积分形式和梯度权重；旧 clipped potential 只能作为 ablation / legacy caveat。

## FM005：strict denominator branch 被 epsilon 公式替代

症状：文档声称严格可行，但实现用 denominator-plus-epsilon 得到近似投影，`drift_pred_after` 可能仍超过 budget。

应对：理论和 invariant 使用 strict branch；实现记录 `denominator_H` 和 `denominator_skip_rate`。

## FM006：projection 过强导致学习变慢

症状：KL spike 降低但 reward / accuracy 明显停滞。

应对：先比较 E002 fixed/zero budget，再在 E003/E004 检查 risk-adaptive alignment budget。

## FM007：额外 backward 成本过高

症状：throughput 或 wall-clock regression 过大。

应对：先做 CASA-layer default；CASA-k 只能作为后续 system extension。

## FM008：drift proxy 噪声过大

症状：alignment 与 KL spike / validation dip 无明显相关性。

应对：先把 E001 标为 diagnostic；尝试 EMA、top-risk batch、Huberized K3 aggregation 或 rerun。

## FM009：sample-level correction 已经足够

症状：在强 rollout correction baseline 上，CASA 没有额外收益。

应对：把 CASA 定位为 complementary update-level control；测试 K3-RS + CASA 或 Geo-RS + CASA。

## FM010：layer local budget 被误当成 full global projection

症状：layer logs 看似满足 local cap，但 global behavior 不清楚，或 projection 过于保守。

应对：记录 coverage、`layer_budget_sum` 和 `global_budget`；声明 local budget 不等价于 full global projection。

## FM011：代码堆积导致不知道错在哪里

症状：连续 patch 多个机制后，结果变差但无法归因。

应对：一个 experiment branch 只验证一个 idea；失败代码不合入 family；每次改动必须有 CCL 和 patch review。

## FM012：未记录完成阈值导致 baseline 被误判

症状：run 有 eval accuracy、wandb summary 和 checkpoint，但 completion 规则没有写清楚，导致已满足人工完成阈值的 baseline 被误判为 partial / needs_rerun。

应对：E000 baseline 的 run notes 和 analysis 必须写明人工完成阈值。本轮规则为超过 200 step 即视为完成；seed 缺失、KL spike count 缺失和成本指标缺失应作为比较限制记录，但不自动否定单次 baseline anchor。

## FM013：zero-budget projection 数学自洽但训练坍塌

症状：`drift_pred_after <= b_B`、`denominator_H` 和 `denominator_skip_rate` 都自洽，但 `projection_rate` 接近 1，`projection_strength` 偏高，MATH-500 / reward 快速坍塌，response length clip ratio 升高到接近 max-length regime。

当前证据：`CASA-v1_E002_R002` 中 162/163 个 projection step 的 `drift_pred_before>0`，`drift_pred_after>1e-6` 为 0/163，`projection_rate` mean=0.867；但 eval 在 step 150/155 为 0.000、step 160 为 0.008，且 throughput regression 明显。

应对：不要把 projection arithmetic 通过误判为 E002 accepted。先做 projection-disabled diagnostic control；再做 nonzero budget、低 projection frequency、projection_strength cap、high-risk-only projection 和 response_length clip abort/alert ablation。E002 non-collapsing 前不进入 E003。
