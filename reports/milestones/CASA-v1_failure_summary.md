# CASA-v1 失败总结报告

> 本文是自包含总结。除正文引用的图片外，读者不需要再阅读 registry、ledger、analysis 或旧 retrospective 才能理解 CASA-v1 是什么、跑了什么、为什么冻结。
>
> 状态：CASA-v1 于 2026-06-18 冻结。冻结含义是：在已观测的 tau=16 单 seed 设置下，CASA-minimal projection 明显负向，继续沿该 family 投入的经验价值不足。它不是多 seed 统计证伪，也不是对未实现的 CASA-default / enhanced / system 层的判定。
>
> 图表：本文使用 `figures_casa_v1_failure/` 下的 fig1-fig8。图片由同目录的脚本从 packaged manual-run CSV 生成。

---

## 1. CASA-v1 是什么

### 1.1 核心问题

CASA 是 **Counterfactual Alignment for Stale-policy Adaptation**。它针对异步 / stale LLM RL 里的一个具体稳定性问题：

> 当前 actor update 会不会在 fixed stale batch 上继续放大 current policy 与生成该 batch 的 behavior policy 之间的 drift？

CASA 的关注点不是「这个 stale 样本要不要过滤」，也不是把 KL penalty 加进 loss；它关注的是 optimizer 原本要施加的参数位移 `u_0` 是否沿 stale drift direction 继续推进。如果超过预算，就把 `u_0` 投影回安全半空间。

### 1.2 需要精确区分的五层

CASA-v1 不是一坨固定 recipe。它分成五层，其中这次真正跑失败的是 **CASA-minimal projection**，不是所有层。

| 层级 | 定义 | 本轮是否测试 |
|---|---|---|
| CASA principle | update-level stale drift alignment control：判断并约束 `d_B^T u` | 部分测试 |
| CASA-minimal | fixed-batch drift + post-optimizer `u_0` + Euclidean half-space projection + fixed/zero budget | **已测试，结果负向** |
| CASA-default | Huberized K3 + sqrt-Fisher-derived metric + risk-adaptive budget + CASA-layer | 未实现、未运行 |
| CASA-enhanced | `Omega_B`、`log1p`、global/layer budget 消融、CASA-full oracle | 未运行 |
| CASA-system | CASA-k、multi-version active-set、top-k behavior version | 未运行 |

这一区分很重要。说「CASA-v1 失败」在本文里严格指：

> 已实现的 CASA-minimal projection 在 tau=16 单 seed 下失败，且失败来自 projection 干预本身。

它不等价于「CASA principle 被统计证伪」，也不等价于「CASA-default/Fisher/risk-adaptive budget 失败」。

### 1.3 核心数学对象

对 stale batch `B` 中的 response token，定义 behavior-current log-ratio：

$$r_t(\theta)=\log\pi_\theta(a_t|h_t)-\log\pi_b(a_t|h_t)$$

CASA-v1 使用 Huberized K3 fixed-batch drift proxy：

$$D_B^\star(\theta)=\frac{1}{N_B}\sum_{t\in B}\psi_c(r_t(\theta)),\quad \psi_c'(r)=\exp(\mathrm{clip}(r,-c,c))-1$$

它的 drift direction 是：

$$d_B^\star=\nabla_\theta D_B^\star(\theta)$$

给定 optimizer proposed update `u_0`，CASA 的一阶放大分数是：

$$m_B(u_0)=d_B^{\star\top}u_0$$

如果 `m_B(u_0)>b_B`，则在 fixed-batch 一阶近似下，这一步 update 会继续扩大 stale drift，CASA 将 `u_0` 投影到：

$$d_B^{\star\top}u\le b_B$$

本轮 E002 实现的是 Euclidean minimal projection：

$$u^\star=u_0-\alpha d_B^\star$$

其中 strict branch 为：

$$\alpha=\frac{d_B^{\star\top}u_0-b_B}{d_B^{\star\top}d_B^\star}$$

仅当 `d_B^{*T}u_0>b_B` 且 denominator 足够大时触发。E002 没有实现 Fisher-derived metric、risk-adaptive budget、CASA-layer、`Omega_B` 或 CASA-k。

### 1.4 实验阶梯

| 实验 | 作用 | 实际状态 |
|---|---|---|
| E000 | stale baseline anchoring | tau16 accepted；tau64 uploaded |
| E001 | diagnostic-only，不投影 | tau16/tau64 uploaded，但核心 `m_B(u_0)` 未被观测 |
| E002 | CASA-minimal projection smoke | projection-on 两个 run 均负向；projection-off control 健康 |
| E003 | CASA-default layer | 未实现、未运行 |

共同设置：Qwen2.5-Math-7B，GSM8K 训练，MATH-500 eval，GRPO，单 seed (`data_loader_seed=42`)。早期 projection 实验全部是 tau=16；后续补了 tau=64 baseline 和 diagnostic-only，但 tau=64 从未启用 projection。

---

## 2. 做了什么实验

当前可用于结论的有效 run 共 7 个，另有 1 个早期 mis-run 已判为 invalid，不纳入结论。

| Run | 实验 | tau | projection | diagnostic | 状态 | eval best / last |
|---|---|---:|---|---|---|---|
| E000_R002 | baseline | 16 | OFF | OFF | accepted baseline | 0.770 / 0.762 |
| E000_R003 | baseline | 64 | OFF | OFF | result_uploaded | 0.758 / 0.692 |
| E001_R003 | diagnostic-only | 16 | OFF | ON | result_uploaded | 0.780 / 0.742 |
| E001_R001 | diagnostic-only | 64 | OFF | ON | result_uploaded | 0.760 / 0.730 |
| E002_R002 | CASA-minimal, `b=0` | 16 | ON | ON | rejected | 0.724 / 0.008 |
| E002_R003 | same-code control | 16 | OFF | OFF | analyzed | 0.758 / 0.730 |
| E002_R004 | CASA-minimal, `b=0.05` | 16 | ON | ON | analyzed | 0.744 / 0.588 |

E000_R001 是用户确认的错误 run，不参与任何比较。

### 2.1 最关键的控制关系

E002_R002、E002_R003、E002_R004 是本报告最重要的三条曲线：

- E002_R002：projection ON，budget=0，eval 在 step 150/155 为 0.000，step 160 为 0.008。
- E002_R003：同一份修复后代码，projection OFF，训练健康，throughput 与 baseline 持平。
- E002_R004：同一份修复后代码，projection ON，budget=0.05，全程净负，且出现最大的 `grad_norm` / `ppo_kl` spike。

E002_R003 干净排除了「同代码路径、环境、eval 口径、commit provenance」这类混淆：只关掉 projection 后训练恢复健康，所以失败来自 projection 干预。

### 2.2 新补充的 tau64 / E001 信息

D012 后补了 tau=64 baseline 与 E001 diagnostic-only：

- tau64 baseline 的 `eval last` 从 tau16 baseline 的 0.762 降到 0.692，`rollout_corr/kl mean` 从 9.56 升到 22.53，说明高 staleness 确实更难。
- E001 diagnostic-only run 本身健康，说明 forward drift/ratio 诊断没有明显破坏训练。
- 但 E001 diagnostic-only 不构造 proposed update `u_0`，所以 `alignment`、`drift_pred_before`、`update_norm`、`drift_norm` 全程为 0。它没有真正观测 CASA 的核心量 `m_B(u_0)`。

因此 E001 从「没跑」更新为「跑了，但没有观测核心 alignment 前提」；结论仍是 `inconclusive`，但原因更精确。

---

## 3. 为什么会失败

### 总判断：机制绿，结果红

CASA-minimal 的投影算术是正确的：`drift_pred_after` 被严格压到预算内，`denominator_skip_rate=0`，drift gradient 也被正确填充。

问题是训练结果：projection-on arm 明显降低 MATH-500 eval，并把它本来要改善的稳定性指标弄得更差。也就是说，失败不是「投影没投对」，而是「投影目标在这个设置里删除了 task-useful update 分量」。

### 3.1 图一：eval 曲线显示 projection-on 直接负向

![eval accuracy](figures_casa_v1_failure/fig1_eval_accuracy.png)

结论很直接：

- baseline 与 projection-off control 最终都保持在 0.73-0.76。
- `b=0` projection arm 在 step 140 后断崖式坍塌，最终 0.008。
- `b=0.05` projection arm 没有坍塌到 0，但全程低于 baseline，最低 0.046@180，最终 0.588。

这不是小幅回归，而是 projection-on 条件下的主任务失败。

### 3.2 图二：稳定性指标没有改善，反而更差

![stability panel](figures_casa_v1_failure/fig2_stability_panel.png)

下表使用 shared-prefix `step<=163`，因为 `b=0` run 在 step 163 后中断。

| 指标 | baseline | projection OFF | projection ON, `b=0` | projection ON, `b=0.05` |
|---|---:|---:|---:|---:|
| `rollout_corr/kl` mean | 4.51 | **1.69** | 2.14* | **5.67** |
| `actor/ppo_kl` max | 2.05 | 1.32 | 2.30 | **10.28** |
| `actor/grad_norm` p95 / max | 40 / 128 | 51 / 95 | 80 / 281 | **233 / 517** |
| `actor/entropy` mean / max | 0.20 / 0.60 | 0.21 / 0.59 | **0.69 / 5.35** | 0.27 / 0.61 |
| `response_length/clip_ratio` last | 0.957 | 0.404 | 0.804 | 0.870 |

`b=0` 的 KL mean 看似不高，但这是坍塌后的假象：policy 已退化，KL 自然下降，不能解释成稳定性收益。`b=0.05` 则是更清楚的反例：它没有完全坍塌，但 `ppo_kl`、`grad_norm` 和 `rollout_corr/kl` 都是最差。

因此 CASA-minimal 没有降低 instability；它把 instability 换成了两种更坏的形态。

### 3.3 图三：成本失败真实存在，但不是主坍塌原因

![throughput](figures_casa_v1_failure/fig3_throughput.png)

projection 路径需要额外 drift backward 与临时 optimizer step：

- throughput 从约 1163 tok/s 降到约 721-727 tok/s，约 -34%。
- actor update 时间约 1.9-2.2 倍。
- 显存从约 115.4 GB 增到约 122.8 GB。

这足以构成成本失败。但它不是 eval 坍塌主因：projection-off control 使用同一份代码且吞吐正常、训练健康。主因仍是 projection 改写了 update。

### 3.4 图四：投影机制本身通过 smoke test

![mechanism drift](figures_casa_v1_failure/fig4_mechanism_drift.png)

E002 机制检查非常干净：

- `b=0`：`drift_pred_before>0` 在 162/163 步出现；投影后 `drift_pred_after>1e-6` 为 0/163，最大约 5.96e-08。
- `b=0.05`：projection 触发 175/264 步，`drift_pred_after` 被 cap 到 0.05 预算线。
- 两个 projection run 的 `denominator_skip_rate=0`，说明 strict branch 没有退化。
- `drift_grads_all_none=0`，说明 drift gradient 没有 silent missing。

所以不能把失败归因为符号错、denominator 错或 FSDP drift gradient 缺失。数学机制执行正确。

### 3.5 图五：budget 是 harm-dial，不是救命旋钮

![budget harm-dial](figures_casa_v1_failure/fig5_budget_harmdial.png)

`b=0` 与 `b=0.05` 构成一个清晰的单变量对照：

- `b=0`：projection rate 均值约 0.87，几乎每步触发，结果完全坍塌。
- `b=0.05`：projection rate 降到约 0.49，结果从「死」变成「活但明显更差」。

这说明小 budget 的确在控制伤害强度，但没有出现「放松 budget 后转正」的迹象。本轮证据更支持：

> projection 强度越大，伤害越大；放松一点只会缓解伤害，不会自动产生稳定性收益。

### 3.6 图八：更深层的机制解释，drift 在 tau16 上就是 learning

![drift is learning](figures_casa_v1_failure/fig8_drift_is_learning.png)

这张图补上了最关键的机制解释。

左图显示，projection-on run 中 `drift_pred_before=d_B^T u_0` 几乎总是正的。也就是说，正常 GRPO optimizer update 几乎每步都会增加 behavior-current drift。CASA-minimal 把这种现象视为「stale drift amplification」并进行投影。

但在 tau=16、baseline 已经能健康学习的情况下，这个正的 `d_B^T u_0` 很可能不是异常信号，而是学习本身：

- behavior policy 是旧 policy；
- current policy 通过 RL 学习会自然离开旧 behavior；
- 在固定 stale batch 上，task-useful update 很容易表现为增加 `D_B^*`；
- always-on / low-budget projection 因此会系统性删除学习方向。

右图显示两个 projection budget 对应两种不同失败模式：

- `b=0`：entropy 最大值暴涨到 5.35，response length clip ratio 后段升高，像是被强投影饿死了正常学习方向，退化到长回答 / max-length regime。
- `b=0.05`：entropy 不爆，但 `grad_norm` max 516、`ppo_kl` max 10.28，像是放松投影后没有解决目标错配，反而引入优化不稳定。

这比「投影过强」更精确：**CASA-minimal 的判别量在低 staleness 健康训练中把 learning drift 和 harmful stale drift 混在了一起**。当 `d_B^T u_0` 几乎每步为正时，zero-budget/low-budget projection 不是偶发安全刹车，而是持续改写主优化过程。

### 3.7 图六：tau64 提供 headroom，但没有测试 projection

![staleness headroom](figures_casa_v1_failure/fig6_staleness_headroom.png)

tau64 baseline 的确比 tau16 更不稳定：

| 指标 | tau16 baseline | tau64 baseline | tau16 diagnostic | tau64 diagnostic |
|---|---:|---:|---:|---:|
| eval best | 0.770 | 0.758 | 0.780 | 0.760 |
| eval last | 0.762 | **0.692** | 0.742 | 0.730 |
| `rollout_corr/kl` mean | 9.56 | **22.53** | 9.32 | 10.95 |
| `rollout_corr/kl` max | 79.9 | **140.0** | 106.3 | 106.7 |

这说明 CASA 的目标区间确实存在：更高 staleness 带来更大 KL 和更差 last eval。但这个证据不能挽救 E002，因为 tau64 上只跑了 baseline/diagnostic，没有启用 projection。

因此更精确的说法是：

> CASA-minimal 在 tau16 上失败；tau64 显示更有 headroom，但 high-staleness projection 仍未测。

### 3.8 图七：E001 的 alignment 前提仍没有被观测

![alignment premise gap](figures_casa_v1_failure/fig7_alignment_premise_gap.png)

E001 运行后，最重要的结论不是「alignment 前提通过了」，而是「alignment 前提仍不可判定」。

原因：

- E001 diagnostic-only 会记录 `huber_k3_drift`、ratio、clip rate、`omega` 和 `risk_log1p`。
- 但它不会构造 proposed update `u_0`。
- 因此 `alignment`、`drift_pred_before`、`update_norm`、`drift_norm` 在两个 E001 run 中全程为 0。

图七左图把这个 observability gap 画成矩阵：E001 有 forward drift 诊断，但缺少 `m_B(u_0)`；E002 projection-on run 有 `m_B(u_0)`，但 update 已经被 projection 改写，且 run 本身坍塌，不能作为自然训练下「alignment 预测未来不稳定」的干净证据。

所以 CASA 的核心前提仍是：

> 未观测，不是通过，也不是被反驳。

### 3.9 失败归因排序

按当前证据强弱，根因排序如下。

| 排名 | 假设 | 判断 |
|---|---|---|
| 1 | `d_B^T u_0` 在 tau16 健康训练中主要捕捉 learning drift，而不只是 harmful drift | 最强解释；由 `drift_pred_before` 几乎总为正和 projection-on 负结果支持 |
| 2 | always-on / low-budget projection 过强，持续删除 task-useful update 分量 | 强支持；`b=0` 坍塌，`b=0.05` 缓解但仍负 |
| 3 | tau16 baseline 本身足够稳定，稳定性方法缺乏收益空间 | 支持；baseline/proj-off 均健康，tau64 才显示更大 headroom |
| 4 | 额外 backward / optimizer 临时 step 带来的成本 | 真实存在，但不是坍塌主因 |
| 5 | 实现 bug、eval 口径错误、behavior/current log-prob 混淆 | 基本排除；projection-off control 健康，projection logs 自洽 |
| 6 | Fisher metric / risk-adaptive budget / layer default 可解决问题 | 未测；不能用本轮结果判定 |

最准确的一句话归因是：

> CASA-minimal 的数学目标在 tau16 健康训练中与任务学习目标冲突：它把当前 policy 离开旧 behavior policy 的正常学习位移当作 stale drift amplification 持续移除，于是 `b=0` 造成学习 starvation，`b=0.05` 造成净负并放大优化不稳定。

---

## 4. 四层判定

| 层 | 结论 |
|---|---|
| 经验观察 | `clearly_negative`：projection ON 在 tau16 单 seed 下明显负向 |
| 证据置信度 | `medium`：只有单 seed；机制正确性子结论可更高，但性能结论不能超过 medium |
| 科学结论 | CASA-minimal 稳定性收益在 observed run 上被反驳；E001 alignment 前提仍 `inconclusive`；E003 default 仍 `inconclusive` |
| 实践决策 | 冻结 CASA-v1：停止把 always-on / low-budget CASA-minimal projection 当作可推进 family |

### 4.1 可以成立的结论

- CASA-minimal projection 的 arithmetic 是正确的。
- 在 tau16 单 seed 上，projection 干预导致主性能明显变差。
- 失败来自 projection 干预，而不是同代码路径、eval、环境或 obvious implementation bug。
- budget 在已测范围 `{0, 0.05}` 内表现为 harm-dial。
- E001 diagnostic-only 健康，但没有观测核心 `m_B(u_0)`。
- tau64 baseline 显示更高 staleness headroom，但 tau64 projection 未测。

### 4.2 不能外推的结论

- 不能说 CASA 被多 seed 统计证伪。
- 不能说 alignment 前提被证伪；它仍未被干净观测。
- 不能说 CASA-default/Fisher/risk-adaptive layer 失败；E003 未实现、未运行。
- 不能说 high-staleness projection 失败；tau64 上 projection 从未开启。
- 不能说所有 budget 或 gating 变体失败；只测了 always-on `b=0` 与 `b=0.05`。

---

## 5. 可保留与不可沿用

### 5.1 可保留

- stale rollout FIFO / tau infrastructure：已支持 tau16/tau64 run。
- Huberized K3 forward diagnostic：能记录 drift、ratio、clip rate、risk 等，不改变训练主路径。
- FSDP drift-gradient capture 与 self-check：projection run 中 drift grads 正常填充，denominator branch 自洽。
- manual-run packaging 与图表分析流程：已经能复现 eval、KL、throughput、projection 机制图。

### 5.2 不可作为默认训练规则沿用

- always-on zero-budget projection。
- low-staleness tau16 下的 standalone CASA-minimal Euclidean projection。
- 在没有干净 alignment premise 证据前，把 `d_B^T u_0>0` 直接等同于 harmful stale drift amplification。

---

## 6. 最终总结

CASA-v1 的失败不是简单的「代码写错」或「图表波动」。相反，E002 最关键的 smoke test 通过了：post-optimizer `u_0` 被正确构造，Huberized K3 drift gradient 被正确捕获，strict half-space projection 把 `drift_pred_after` 压到预算内，denominator 没有退化。

真正的问题是方法目标与当前训练动力学冲突。在 tau=16 的健康 GRPO 训练中，current policy 离开旧 behavior policy 往往就是学习的一部分；`d_B^T u_0` 几乎每步为正，说明 CASA-minimal 会把正常学习位移频繁判成需要抑制的 stale drift amplification。于是 `b=0` 把学习方向压得太狠，导致 entropy/length degenerate collapse；`b=0.05` 放松后仍净负，并出现更大的 grad_norm / ppo_kl spike。

新补的 tau64 baseline 说明高 staleness 确实有更多不稳定 headroom，但 tau64 projection 没跑；新补的 E001 diagnostic 说明 forward drift 诊断健康，但没有构造 `u_0`，所以核心 alignment 前提仍未观测。最终结论应保持精确：**CASA-minimal projection 在当前 observed tau16 single-seed 设置下失败，足以冻结 CASA-v1 family 的这条实现路线；但这不是对 CASA principle、CASA-default 或 high-staleness projection 的统计性终局判定。**
