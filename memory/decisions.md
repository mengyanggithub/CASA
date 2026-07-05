# CASA Decisions / 决策记录

## D001：重新开始后的 active family 定为 CASA-v1

```text
date: 2026-05-14
status: archived
superseded_by: D005
```

理由：用户希望从新 idea 重新开始，旧 Casa-v1 / Casa-v2 只作为历史背景，不污染新的主账本。该决策仍保留，但 active source 已由 D005 更新。

## D002：旧 source 保留为 provenance

```text
date: 2026-05-14
status: archived
superseded_by: D005
```

旧 `references/CASA_New_Idea_decoupled.md` 保留为 legacy / superseded provenance，不再作为 active source-of-truth。

## D003：第一轮顺序必须 baseline -> diagnostic -> projection

```text
date: 2026-05-14
status: accepted
```

理由：直接实现 CASA-layer 容易出现代码堆积但无法判断是 idea 错、实现错、baseline 错还是 eval 错。先固定 baseline，再验证 alignment 诊断，最后实现 projection。

## D004：multi-version active-set projection 暂不进入第一轮

```text
date: 2026-05-14
status: accepted
```

理由：multi-version extension 有论文潜力，但会显著增加实现复杂度。只有在 single / top-1 behavior version 的 alignment、minimal projection 和 default layer 有正向信号后，再进入后续 system / appendix 阶段。

## D005：active source updated to revised-final

```text
date: 2026-05-19
status: accepted
```

Active source-of-truth 更新为：

```text
references/CASA_New_Idea_decoupled_revised_final.md
```

Supporting decomposition / planning guide 登记为：

```text
references/CASA_complexity_decomposition_checked.md
```

旧 source：

```text
references/CASA_New_Idea_decoupled.md
```

只作为 legacy / superseded source retained for provenance。

## D006：实验阶梯按 CASA 层级拆分

```text
date: 2026-05-19
status: accepted
```

在任何 run 开始前，将 planned ladder 拆为：

```text
E000 baseline anchoring
E001 diagnostic, no projection
E002 CASA-minimal projection smoke
E003 CASA-default layer MVP
```

理由：避免把 default / enhanced / system 组件塞进最小 projection claim，保证每一步可诊断。

## D007：CASA-k 和 multi-version deferred

```text
date: 2026-05-19
status: accepted
```

CASA-k、multi-version top-k constraints 和 active-set small QP 属于 CASA-system / appendix extension。它们不继承 exact per-step fixed-batch projection guarantee，不进入第一轮 MVP。

## D008：撤销 CASA-v1_E000_R001 baseline anchor

```text
date: 2026-06-01
status: invalid_result
run_id: CASA-v1_E000_R001
analysis_file: null
```

理由：用户在 2026-06-01 明确说明该 run 跑错，要求先删除当前 `CASA-v1_E000_R001` 实验记录，并保留 `log` 开头的原始日志文件。因此该 run 不再作为 CASA-v1 的 baseline anchor；`current_baseline_run` 和 `current_best_run` 置空，`next_experiment` 回到 `CASA-v1_E000`，等待重新登记或重跑有效 baseline。

## D009：接受 CASA-v1_E000_R002 作为当前 tau=16 baseline anchor

```text
date: 2026-06-09
status: accepted
run_id: CASA-v1_E000_R002
analysis_file: analysis/run_summaries/CASA-v1_E000_R002.md
comparison_file: analysis/comparisons/CASA-v1_E000_R002_vs_CASA-v1_E002_R002.md
```

理由：`CASA-v1_E000_R002` 使用 tau=16 stale baseline、Qwen2.5-Math-7B、GSM8K train、MATH-500 eval、GRPO，并在 config 中记录 seed/data_loader_seed=42。该 run 在 step 264/280 后 SIGTERM，但超过本轮 200-step 完成阈值；MATH-500 eval best=0.770，last recorded eval=0.762。它可以作为当前 tau=16 E002 smoke 的有限 baseline anchor，但不是最终 paper-level 多 seed baseline。

## D010：拒绝 CASA-v1_E002_R002 zero-budget minimal 配置并暂停进入 E003

```text
date: 2026-06-09
status: rejected
run_id: CASA-v1_E002_R002
experiment_status: needs_ablation
analysis_file: analysis/run_summaries/CASA-v1_E002_R002.md
comparison_file: analysis/comparisons/CASA-v1_E000_R002_vs_CASA-v1_E002_R002.md
```

理由：`CASA-v1_E002_R002` 的 strict projection arithmetic 自洽：`drift_pred_after` 基本被压到 0，`denominator_skip_rate` 为 0，projection logs 完整。但 main eval 在 step 150-160 崩到 0.000/0.008，response length clipping 进入高风险区，throughput 与 actor update time 明显退化。该结果说明当前 always-on zero-budget CASA-minimal 配置失败，不能进入 `CASA-v1_E003` default layer。下一步应回到 E001 diagnostic / E002 budget-frequency-strength ablation。

## D011：在资源受限下冻结 CASA-v1（单 seed 明显负结果）

```text
date: 2026-06-18
status: frozen
family_id: CASA-v1
frozen_reason: single-seed clearly negative result under resource constraints
retrospective_file: reports/milestones/CASA-v1_single_seed_negative_retrospective.md
comparison_file: analysis/comparisons/CASA-v1_E000_E003_single_seed_summary.md
```

理由：在 tau=16、单 seed（data_loader_seed=42）下，CASA-minimal projection 明显负向 —— `CASA-v1_E002_R002`（budget=0 always-on）eval 坍塌到 0.008，`CASA-v1_E002_R004`（budget=0.05）全程净负且在 `actor/grad_norm`（max 516）、`actor/ppo_kl`（max 10.28）、`rollout_corr/kl`（mean 5.67）上比 baseline 和 projection-off control 更差。projection-off control `CASA-v1_E002_R003`（同修复代码）健康（eval 0.730、throughput 与 baseline 持平），干净证明坍塌来自 projection 干预本身。

provenance 已澄清：E002_R002 运行时工作区已应用 FSDP drift-gradient fix，仅在 run 之后才作为 commit 4f3131f 提交（证据：R002 CSV 含 fix-only 列 `casa/drift_grads_all_none` 全 0、且 casa 列集与 post-fix R004 一致）。因此负结果**不是** pre-fix 实现 artifact，也**不是** eval 口径错误 —— 机制 smoke（projection 算术自洽）通过。

四层结论：
- empirical observation = `clearly_negative`
- evidence confidence = `medium`（单 seed，按 regression_checklist §11 上限封顶）
- scientific conclusion = `contradicted_on_observed_run`（CASA-minimal 稳定性收益）；E001 alignment 前提与 E003 default layer 从未运行，为 `inconclusive`，**非** `universally_contradicted`
- practical decision = `freeze_due_to_negative_result_and_resource_limit`

冻结含义：当前设置与 seed 预算下停止 CASA-v1 投入，预期价值不足。**不**声称多 seed 统计证伪、**不**自动开 CASA-v2、**不**要求补 seed。可选的未来 revalidation（多 seed + 先补 E001 + 更高 staleness）记为 `deferred`，不进入 active queue。决定基于：run 有效、负幅度大、机制诊断无值得继续的信号、且无资源再跑 seed —— 四者同时成立。

## D012：开启 CASA-v2 方法线

```text
date: 2026-07-05
status: accepted
family_id: CASA-v2
parent_family: CASA-v1
parent_tag: freeze/CASA-v1-single-seed-negative
parent_commit: 5d3b2ff14fc4bab3de13a15bfa304232655805ac
source_file: references/CASA_v2.md
```

理由：CASA-v1 的 negative result 显示 raw drift projection 目标过宽，容易把 tau=16 健康 GRPO 中的正常 learning drift 当作 harmful stale drift。CASA-v2 改变核心控制对象：从普通 fixed-batch behavior-current drift 转为已经越过 sequence-level IS boundary 的 violation growth。

CASA-v2 的核心问题是：

```text
这一步 optimizer proposed update 是否让已经越界的 sequence IS ratio 更越界？
```

而不是：

```text
这一步是否让 current policy 离 behavior policy 更远？
```

继承：

- stale rollout / behavior log-prob provenance 基础设施；
- manual-run provenance 规则；
- diagnostic-only logging 的工程模式；
- post-optimizer delta 与 strict denominator branch 的实现经验；
- CASA-v1 的 failure analysis 和 failure modes。

丢弃为默认训练规则：

- CASA-v1 always-on / zero-budget raw drift projection；
- CASA-v1 CASA-minimal Euclidean raw drift projection 作为 standalone default；
- 不区分 in-bound learning drift 与 out-of-bound sequence IS violation 的触发规则。

初始化实验阶梯：

```text
CASA-v2_E000 = baseline anchor / clean starting point
CASA-v2_E001 = sequence IS boundary diagnostic, logging-only, no projection
CASA-v2_E002 = boundary projection MVP
```

边界：

- 本决策只初始化研究文件和计划；
- 不修改训练代码；
- 不启动训练；
- E001 diagnostic 通过前，不实现 E002 projection；
- Fisher、adaptive budget、CASA-k、multi-version active set 均不进入 CASA-v2 第一轮主方法。
