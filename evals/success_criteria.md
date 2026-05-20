# CASA Success Criteria

本文件定义 CASA 实验如何判断 accepted、rejected、inconclusive、needs_rerun 或 invalid_result。

## E000：baseline reconstruction

E000 的目标不是证明方法有效，而是建立比较锚点。

有效 baseline 条件：

- run id、commit、config、seed 可追踪；
- main performance 和 stability metrics 齐全；
- eval script、dataset、prompt template、reward function 口径明确；
- behavior log-prob availability 已记录；
- 后续 candidate 能够复用同一 eval 口径。

如果不满足，标记为 `needs_rerun` 或 `invalid_result`。

## E001：staleness alignment diagnostic

可以标记为 `accepted` 的条件：

- `m_B(u_0)` / alignment 与 KL spike、ratio tail 或 validation dip 有明显关系；
- `casa/huber_k3_drift`、ratio fields 和 KL logs 足以解释机制；
- 结果不是单个 outlier step；
- 至少有 baseline 可比；
- 诊断日志没有改变训练行为；
- 没有发现 behavior/current log-prob 混淆。

如果 alignment 与不稳定性完全无关，应标记为 `rejected` 或 `inconclusive`，并暂停 E002。E001 不需要证明所有 paper claim。

## E002：CASA-minimal projection smoke

可以标记为 `accepted` 的条件：

- projection step 上 `drift_pred_after <= b_B` 或显著低于 `drift_pred_before`；
- strict denominator branch、`denominator_H` 和 `denominator_skip_rate` 自洽；
- projection rate 和 projection strength 可解释；
- KL spike risk 下降或至少不恶化；
- main eval 指标不显著下降；
- throughput / wall-clock regression 可接受；
- 没有违反 `memory/code_invariants.md`。

E002 只验证 minimal projection 机制，不要求证明 default layer、enhanced risk controller 或 system extension。

## E003：CASA-default layer MVP

只有同时满足下面大部分条件，才可以标记为 `accepted`：

- 与 stale baseline 和 E002 minimal 相比，主要 eval 指标没有显著下降；
- KL spike count 明显下降；
- seed variance 下降或至少没有恶化；
- `drift_pred_after`、budget logs 和 denominator logs 自洽；
- sqrt-Fisher-derived metric source 清楚；
- layer local budget coverage 可解释；
- throughput / wall-clock regression 在可接受范围内；
- 至少 3 seeds 支持该结论；
- 没有发现 config、eval 或代码语义不匹配。

## E004 / E005

E004 和 E005 当前为 `deferred`。只有在 E003 有可解释 signal 后才进入。不要用它们反向证明 CASA core。

## Rejected

出现下面情况之一，可标记为 `rejected`：

- 主要 eval 指标显著下降，且稳定性没有明显收益；
- KL spike 和 seed variance 没有改善；
- projection 导致训练明显停滞；
- 多 seed 重复显示负向结果；
- 核心 hypothesis 被诊断实验反驳。

## Inconclusive

出现下面情况时，应标记为 `inconclusive`：

- 只有单 seed；
- 指标有冲突，无法判断；
- 结果波动较大；
- baseline 不够完整；
- 成本或日志缺失导致无法判断机制；
- 改动太多，无法归因。

## Needs Rerun

出现下面情况时，应标记为 `needs_rerun`：

- 日志基本完整，但 seed 不足；
- run 中断或训练步数不足；
- artifact 可用但存在轻微 config 疑点；
- 需要同 config 复现。

## Invalid Result

出现下面情况时，应标记为 `invalid_result`：

- eval script 与 baseline 不一致；
- prompt template 或数据切分改变；
- config 严重不匹配；
- behavior log-prob 丢失或被 current log-prob 覆盖；
- 关键 CASA 日志全部缺失；
- projection 符号、strict branch 或 denominator logs 明显错误；
- 代码实现明显违反 `memory/code_invariants.md`。

## Family 级决策

继续当前 family 的条件：

- 失败是局部实现或超参问题；
- 核心 hypothesis 尚未被反驳；
- 代码改动仍可审查；
- 下一轮实验有明确高信息增益。

冻结当前 family 的条件：

- 核心 hypothesis 被反复反驳；
- 继续修补导致不可追踪代码堆积；
- eval 口径错误导致主要结论作废；
- 新机制与当前 family 本质不同，应另开 family。
