# CASA Failure Taxonomy

本文件用于归纳失败类型，避免反复提出已知低价值 idea。

## F1. Baseline / eval 问题

- baseline run 不可复现；
- eval script 或 prompt template 改变；
- 数据切分不一致；
- 单 seed 波动被误判为方法收益；
- 单 seed 负结果被误判为多 seed 统计证伪（对称错误，见 FM014）。

## F2. Stale drift proxy 问题

- behavior/current log-prob 混淆；
- drift proxy 噪声过大；
- token-level drift 与 sequence-level risk modifier 混用；
- Huberized K3 实现错误；
- 旧 clipped drift 被误当成 safe default。

## F3. Projection 实现问题

- projection 符号错误；
- optimizer displacement 与裸梯度混用；
- strict denominator branch 缺失；
- `a_B` / `b_B` / `m_B(u_0)` 符号混淆；
- post-optimizer projection 破坏 optimizer state 语义。

## F4. Metric / layer 问题

- Fisher-derived metric source 不清楚；
- metric shape / scale 错误；
- layer local budget 被误当成 full global projection；
- layer coverage 不完整。

## F5. 方法本身问题

- alignment 与 instability 无关；
- projection 降低不稳定性但也显著降低学习速度；
- zero-budget / always-on projection 数学上满足半空间约束，但移除 task-useful update component，导致 reward / eval / response length 坍塌；
- sample correction baseline 已解决主要问题；
- 只在单一任务 / 单一 seed 上有效。

## F6. 工程成本问题

- 额外 backward 成本过高；
- projection 路径使 `update_actor` time 约倍增，吞吐下降到不可接受范围；
- logging / diagnostic 过重；
- full projection 无法扩展到实际模型。

## F7. Scope creep 问题

- E002 混入 default / enhanced / system 组件；
- CASA-k 或 multi-version 过早进入 MVP；
- 多个机制同时 patch 导致失败不可归因。

## 使用规则

每次 run analysis 如果发现失败，应把失败归入以上类别或新增类别，并同步更新 `memory/known_failure_modes.md`。
