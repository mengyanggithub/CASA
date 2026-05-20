# CASA-v1_E001：staleness alignment diagnostic, no projection

## 状态

```text
planned
```

## 目的

先验证 CASA 的核心 failure mode：stale drift alignment 是否能解释 KL spike、ratio tail 或 validation dip。

## Hypothesis

在不启用 projection、不改变训练行为的情况下，`m_B(u_0)=d_B^{*T}u_0` 或 normalized alignment 高的 step，更容易对应 KL spike、ratio tail 或后续 validation dip。

## 需要代码改动

预计需要：

```text
CCL-001
```

要求：只增加诊断日志，不启用 projection，不改变 optimizer step。

## 推荐日志字段

```text
casa/drift_norm
casa/update_norm
casa/alignment
casa/drift_pred_before
casa/huber_k3_drift
casa/ratio_mean
casa/ratio_max
casa/drift_clip_pos_rate
casa/drift_clip_neg_rate
train/actor_kl
validation_dip_after_spike
```

E001 不要求 `projection_alpha`、`projection_rate` 或 `drift_pred_after`，因为它不做 projection。

## 手动运行要求

在 E000 baseline 相同设置下运行，至少一个 seed 做 smoke，再扩展到 3 seeds。

## 分析重点

- `m_B(u_0)` / alignment 与 KL spike 是否相关；
- ratio tail 是否与 Huberized K3 drift 同步；
- high alignment 后若干 step 内是否有 validation dip；
- drift proxy 是否稳定；
- diagnostic logging 是否显著影响 throughput；
- 是否足以支持进入 E002。

## 可能结论

- `accepted`：alignment 明显解释部分 KL spike / ratio tail / validation dip，可进入 E002。
- `inconclusive`：日志噪声大或 seed 不足，需要 rerun。
- `rejected`：alignment 与不稳定性基本无关，应暂停 CASA-v1 projection 或重定义 drift proxy。
