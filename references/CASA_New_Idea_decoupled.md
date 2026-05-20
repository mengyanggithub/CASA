# CASA: Counterfactual Alignment for Stale-policy Adaptation

> 核心目标：把异步 / stale LLM RL 中的稳定性问题，从“样本要不要过滤”推进到“当前这一步更新会不会继续放大 stale-policy drift”。CASA 将 stale batch 诱导出的分布漂移方向显式建模，并在 Fisher 几何下对 actor 更新做约束投影，只移除会继续扩大 drift 的有害更新分量。

## 0. 公式渲染说明

这版文档的公式按常见 Markdown / MathJax / KaTeX 渲染器优化：

- 所有 display math 都使用 `$$ ... $$`。
- 不使用 `aligned`、`split`、`cases`、`eqnarray` 等多行环境。
- 每个公式尽量写成单行。
- 不把复杂公式放进 Markdown 表格，避免 `|`、`_`、换行破坏解析。

---

## 1. 一句话 idea

**CASA: Counterfactual Alignment for Stale-policy Adaptation**。

在异步 RL 训练中，一个 batch 通常由较早的 behavior policy 生成，而 actor 更新发生在当前 policy 上。CASA 的核心假设是：stale batch 的风险不只取决于它“有多 stale”，更取决于当前 actor update 是否会把当前 policy 继续推离生成该 batch 的 behavior policy。

CASA 因此不直接做全局阻尼，也不直接按参数敏感度压缩梯度，而是显式构造 stale drift gradient：

$$d_B = \nabla_\theta D_B(\theta)$$

其中 $D_B(\theta)$ 是当前 policy 与 behavior policy 在 stale batch $B$ 上的分布差异。给定原始 actor 更新 $u_0$，CASA 判断：

$$d_B^\top u_0 > 0$$

如果上式成立，说明按照一阶近似，这一步更新会继续增大 stale drift。CASA 只在这种情况下介入，并把 $u_0$ 投影到一个安全半空间内。

最终目标可以压缩成一句话：

> CASA removes the update component that counterfactually increases behavior-current policy drift.

---

## 2. 为什么这个 idea 有潜力

当前异步 LLM RL 的主要矛盾是：rollout 与 training 解耦可以显著提高吞吐，但 stale data 会引入 policy lag、importance ratio 尾部爆炸、KL spike、seed 方差增大和训练不稳定。已有很多方法在 sample/token/sequence 级别做 correction 或 filtering，但它们很少直接回答一个关键问题：

> 这一步 actor update 本身，是否正在沿着 stale drift 的方向继续推进？

CASA 的论文故事更像一个几何化的优化问题，而不是经验公式：

1. **问题定义清晰。** 异步 RL 的核心 failure mode 被定义为 stale drift amplification。
2. **方法动作精准。** 只投影有害方向，不对所有高风险 batch 做 blanket damping。
3. **理论接口干净。** 方法是带闭式解的 Fisher-metric constrained projection。
4. **实验可诊断。** 可以直接记录 alignment、projection rate、drift increment、KL spike count、seed variance。
5. **工程可落地。** 可以从 full projection 降成本到 layer-wise projection 或 periodic projection。

如果实验显示 CASA 在 high-staleness 区域显著降低 KL spike 和 seed variance，并在强 rollout-correction baseline 之上稳定提升，那么它具备 ICLR 级别的完整故事。

---

## 3. 问题定义

设 rollout batch $B$ 由 behavior policy $\pi_b$ 生成，训练时当前 actor 为 $\pi_\theta$。对 response token $t$，定义 log-ratio：

$$r_t(\theta) = \log \pi_\theta(a_t \mid h_t) - \log \pi_b(a_t \mid h_t)$$

其中 $h_t$ 是 prompt 和之前生成 token 形成的上下文，$a_t$ 是当前 token。

定义 token-level stale drift 代理量：

$$D_B(\theta) = \frac{1}{N_B} \sum_{t \in B} \left[ \exp(\operatorname{clip}(r_t(\theta), -c, c)) - r_t(\theta) - 1 \right]$$

其中 $N_B$ 是有效 response token 数，$c$ 是数值裁剪阈值。

为了刻画 sequence-level importance-ratio 风险，定义每条 response 的平均 log-ratio：

$$\bar r_s(\theta) = \frac{1}{|s|} \sum_{t \in s} r_t(\theta)$$

再定义 sequence ratio amplification：

$$\Omega_B(\theta) = \max \left(1, \frac{1}{|B|} \sum_{s \in B} \exp(2 \operatorname{clip}(\bar r_s(\theta), -c_s, c_s)) \right)$$

于是 batch-level stale risk 可以写成：

$$s_B(\theta) = D_B(\theta) \Omega_B(\theta)$$

CASA 使用 $s_B$ 作为风险强度，但最终控制对象不是 $s_B$ 本身，而是当前 actor update 对 $D_B$ 的一阶影响。

---

## 4. 核心几何观点：stale drift amplification

定义 stale drift gradient：

$$d_B = \nabla_\theta D_B(\theta)$$

对一个参数更新 $u$，一阶近似给出：

$$D_B(\theta + u) \approx D_B(\theta) + d_B^\top u$$

如果：

$$d_B^\top u > 0$$

那么这一步更新会继续增大当前 policy 与 behavior policy 在 stale batch 上的分布差异。CASA 将这种现象称为 **stale drift amplification**。

因此 CASA 的安全约束是：

$$d_B^\top u \le b_B$$

其中 $b_B$ 是由 stale risk 自适应决定的 drift budget。risk 越高，$b_B$ 越小；risk 较低时，允许少量正 alignment，以免过度保守。

这个观点的关键是：stale 风险不是只看 batch 静态状态，而是看当前 update 的 counterfactual effect。

---

## 5. Fisher metric：用策略敏感度定义投影几何

给定 actor 梯度 $g$，维护对角 Fisher EMA：

$$F_i \leftarrow \beta F_i + (1 - \beta) g_i^2$$

定义投影使用的对角度量：

$$M_i = \frac{\sqrt{F_i + \epsilon}}{\frac{1}{P} \sum_{j=1}^{P} \sqrt{F_j + \epsilon} + \epsilon}$$

其中 $P$ 是被跟踪参数总数。对应的 Fisher-weighted norm 是：

$$\|u\|_M^2 = \sum_i M_i u_i^2$$

直觉是：在对策略分布更敏感的参数方向上，投影代价更大，更新更保守；在不敏感方向上，允许更自由的调整。

---

## 6. CASA 的约束投影

设 $u_0$ 是原始 actor 更新方向。更准确地说，$u_0$ 是 optimizer 准备施加到参数上的位移，而不是裸梯度。对 SGD，$u_0 = -\eta g$；对 Adam，可以先计算 proposed parameter delta，再对 delta 做投影。

CASA 求解下面的投影问题：

$$u^\star = \arg\min_u \frac{1}{2} \|u - u_0\|_M^2$$

约束为：

$$d_B^\top u \le b_B$$

这个问题有闭式解：

$$u^\star = u_0 - \alpha M^{-1} d_B$$

其中：

$$\alpha = \frac{\max(0, d_B^\top u_0 - b_B)}{d_B^\top M^{-1} d_B + \epsilon}$$

当 $d_B^\top u_0 \le b_B$ 时，$\alpha = 0$，CASA 不改变更新。只有原始更新会明显增加 stale drift 时，CASA 才投影。

因此 CASA 的关键性质是：

> Safe updates pass through unchanged; unsafe updates lose only their stale-amplifying component.

---

## 7. 风险自适应 alignment budget

先定义 Fisher-normalized staleness alignment：

$$A_B(u_0) = \frac{d_B^\top u_0}{\sqrt{u_0^\top M u_0} \sqrt{d_B^\top M^{-1} d_B} + \epsilon}$$

再定义 compressed stale risk：

$$q_B = \log(1 + \max(0, s_B(\theta)))$$

给出 alignment cap：

$$a_B = \frac{a_0}{1 + \lambda_q q_B}$$

最终 drift budget 写成：

$$b_B = a_B \sqrt{u_0^\top M u_0} \sqrt{d_B^\top M^{-1} d_B}$$

直觉是：当 stale risk 小时，允许原始更新和 stale drift 有一定正 alignment；当 stale risk 爆发时，alignment cap 收紧，CASA 更积极地移除危险分量。

默认建议使用：

$$q_B = \log(1 + \max(0, D_B(\theta) \Omega_B(\theta)))$$

这个形式对 heavy-tailed risk 更稳，避免 raw risk 尖峰直接导致过强投影。

---

## 8. Multi-version extension：多个 behavior policy 的安全约束

异步系统里，一个训练 batch 可能混合来自多个 rollout version 的样本。设 behavior version 集合为 $\mathcal V$，每个 version 对应一个 drift：

$$D_v(\theta) = \frac{1}{N_v} \sum_{t \in B_v} \left[ \exp(\operatorname{clip}(r_t^{(v)}(\theta), -c, c)) - r_t^{(v)}(\theta) - 1 \right]$$

对应 drift gradient：

$$d_v = \nabla_\theta D_v(\theta)$$

CASA 可以扩展为多约束投影：

$$u^\star = \arg\min_u \frac{1}{2} \|u - u_0\|_M^2$$

约束为：

$$d_v^\top u \le b_v \quad \text{for all } v \in \mathcal V$$

实际实现中不需要解大规模通用 QP。可以只保留 top-k high-risk versions，或者按 layer 聚合后解小规模 active-set 问题。

这个扩展能把 CASA 从单 batch correction 推到真正的 multi-version asynchronous RL setting。

---

## 9. 算法流程

### 9.1 CASA-full

对每个 actor update step：

1. 用 stale batch $B$ 正常计算 PPO / GRPO actor loss。
2. 得到 optimizer proposed update $u_0$。
3. 用当前 policy log-prob 和 behavior log-prob 计算 $D_B(\theta)$、$\Omega_B(\theta)$、$s_B(\theta)$。
4. 对 $D_B(\theta)$ 求梯度，得到 $d_B$。
5. 用 actor gradient 更新 Fisher EMA，得到 $M$。
6. 计算 $q_B$、$a_B$、$b_B$ 和 $\alpha$。
7. 用 $u^\star = u_0 - \alpha M^{-1} d_B$ 替换原始 update。
8. 应用 $u^\star$，完成 optimizer step。

### 9.2 CASA-layer

为了降低成本，可以按 layer 或 parameter group 投影。对第 $l$ 层：

$$u_l^\star = u_l - \alpha_l M_l^{-1} d_l$$

其中：

$$\alpha_l = \frac{\max(0, d_l^\top u_l - b_l)}{d_l^\top M_l^{-1} d_l + \epsilon}$$

CASA-layer 只需要记录每层的 $d_l^\top u_l$、$d_l^\top M_l^{-1} d_l$ 和 $u_l^\top M_l u_l$，内存和通信压力更低。

### 9.3 CASA-k

CASA-k 每 $k$ 个 update 计算一次 $d_B$，其余 step 复用 drift gradient EMA：

$$\bar d \leftarrow \gamma \bar d + (1 - \gamma) d_B$$

投影时使用 $\bar d$ 替代 $d_B$。这个版本适合大模型长跑。

---

## 10. 推荐实现方式

为了避免 Adam 符号和预条件带来的歧义，推荐先做 **post-optimizer projection**：

1. optimizer step 前保存参数 $\theta$。
2. 正常 optimizer step 得到临时参数 $\theta_{\mathrm{tmp}}$。
3. 定义 proposed update：

$$u_0 = \theta_{\mathrm{tmp}} - \theta$$

4. 计算 CASA projection 得到 $u^\star$。
5. 设置最终参数：

$$\theta \leftarrow \theta + u^\star$$

这种实现直接作用于实际参数位移，因此适用于 Adam、AdamW、Adafactor 等优化器。

如果想做更便宜的版本，可以使用 gradient-space approximation。对 SGD 近似，若 $u_0 = -\eta g$，则：

$$g^\star = g + \frac{\alpha}{\eta} M^{-1} d_B$$

但主实验建议优先使用 post-optimizer projection，理论和实现都更清楚。

---

## 11. 理论命题

### 11.1 一阶 stale drift 控制

如果 $u^\star$ 由 CASA 投影得到，则满足：

$$d_B^\top u^\star \le b_B$$

因此一阶近似下：

$$D_B(\theta + u^\star) - D_B(\theta) \le b_B$$

这说明 CASA 对 stale batch 的 drift 增量给出了显式上界。

### 11.2 Fisher-metric 最小扰动

在所有满足 drift budget 的更新中，CASA 选择离原始 update 最近的那个：

$$u^\star = \arg\min_{u: d_B^\top u \le b_B} \frac{1}{2} \|u - u_0\|_M^2$$

这说明 CASA 不是盲目缩小更新，而是在 Fisher 几何下做最小必要修正。

### 11.3 Smoothness bound

如果 $D_B$ 在 $M$ 范数下是 $L_B$-smooth，则：

$$D_B(\theta + u^\star) \le D_B(\theta) + d_B^\top u^\star + \frac{L_B}{2} \|u^\star\|_M^2$$

结合投影约束：

$$D_B(\theta + u^\star) \le D_B(\theta) + b_B + \frac{L_B}{2} \|u^\star\|_M^2$$

如果再配合 PPO clip、update norm clipping 或 trust-region style step-size control，就能得到 stale drift 的二阶控制解释。

### 11.4 为什么不是简单 KL penalty

KL penalty 会把目标改成：

$$L_{\mathrm{penalty}} = L_{\mathrm{RL}} + \lambda D_B$$

对应梯度为：

$$g_{\mathrm{penalty}} = g_{\mathrm{RL}} + \lambda d_B$$

这种做法无论原始更新是否安全，都会持续惩罚 $D_B$。CASA 只在约束被违反时介入，因此更像 active-set trust region，而不是固定 KL regularization。

---

## 12. 和类似工作的关系

### 12.1 TRPO / PPO

TRPO 用 KL trust region 约束 policy update，PPO 用 clipped surrogate 近似 trust-region 行为。CASA 的共同点是控制 policy update；区别是 CASA 约束的不是新旧参数之间的一般 KL，而是当前 update 对 stale batch behavior-current drift 的一阶增量。

### 12.2 IMPALA / V-trace

IMPALA 通过 actor-learner 解耦提高吞吐，并用 V-trace 修正 off-policy value target。CASA 的问题域同样是 policy lag，但 CASA 不修改 value target，而是直接约束 actor parameter update 的分布漂移方向。

### 12.3 异步 LLM RL 系统

AReaL、decoupled PPO、A-3PO 等异步训练路线关注 generation 与 training 的解耦，以及 stale data 下的 PPO / GRPO 近似。CASA 可以作为 actor-side stabilization module，与这些系统组合使用。

### 12.4 Rollout correction

OpenRLHF 和 veRL 等系统提供了 token-level、sequence-level 或 sample-level correction，例如 TIS、ICEPOP、Seq-Mask-TIS、Geo-RS、K3-RS、Token-TIS 等。CASA 的定位不同：它不替代 sample correction，而是在 correction 之后继续约束 actor update 本身。

### 12.5 GAC: Gradient Alignment Control

GAC 关注异步 RL 中连续梯度方向过度一致导致的 overshooting，并通过 gradient alignment control 缓解。CASA 与其接近，但危险方向的定义不同：GAC 的危险方向来自梯度历史，CASA 的危险方向来自 stale batch 的 behavior-current distribution drift。

一句话区别：

> GAC controls time-gradient alignment; CASA controls distribution-drift alignment.

### 12.6 Natural gradient / K-FAC / Fisher geometry

Natural gradient 和 K-FAC 使用 Fisher 几何来改善优化。CASA 也使用 Fisher metric，但目的不是单纯做预条件，而是在策略敏感空间里定义“离原始 update 最近的安全投影”。

### 12.7 EWC / continual learning

EWC 使用 Fisher 估计参数重要性，防止遗忘。CASA 不把 Fisher 当作静态参数保护强度，而是把 Fisher 作为投影几何，使 stale drift correction 在策略敏感方向上更保守。

### 12.8 PCGrad / GEM / gradient surgery

PCGrad、GEM、A-GEM 等方法通过投影处理多任务或持续学习中的冲突梯度。CASA 借鉴了“投影掉有害分量”的优化思想，但约束不是任务冲突，而是 stale rollout policy 与 current policy 之间的分布漂移。

---

## 13. 实验设计：达到 ICLR 水准需要什么

### 13.1 主实验设置

第一阶段建议沿用已有 stale RL 设置，保证可比性：

- Model: Qwen2.5-Math-7B。
- Train: GSM8K。
- Eval: MATH-500。
- RL algorithm: GRPO 或 PPO-style actor update。
- Staleness: $\tau = 64$。
- Seeds: 至少 5 个。

主要对比：

1. synchronous 或 low-staleness upper bound。
2. stale baseline。
3. scalar KL penalty。
4. scalar gradient damping。
5. parameter-wise damping baseline。
6. sample-level rollout correction，例如 K3-RS、Geo-RS、Token-TIS 或 Seq-Mask-TIS。
7. GAC-style gradient alignment baseline。
8. CASA-layer。
9. CASA-full。

主指标：

- best validation accuracy。
- last validation accuracy。
- mean last accuracy over seeds。
- seed variance。
- KL spike count。
- training throughput。
- wall-clock time to target accuracy。

### 13.2 Staleness scaling

必须展示不同 staleness 下的曲线：

$$\tau \in \{0, 16, 32, 64, 128\}$$

理想结果不是 $\tau = 64$ 单点赢，而是 CASA 在 high-staleness 下退化更慢。

### 13.3 机制图

CASA 论文需要以下机制图：

1. `staleness_alignment`: $A_B(u_0)$ 的时间序列。
2. `alignment_cap`: $a_B$ 的时间序列。
3. `projection_rate`: $\Pr(\alpha > 0)$。
4. `projection_strength`: $\|u_0 - u^\star\|_M / \|u_0\|_M$。
5. `drift_pred_before`: $d_B^\top u_0$。
6. `drift_pred_after`: $d_B^\top u^\star$。
7. `KL spike count`: actor KL 或 K3 KL 超阈次数。
8. `validation dip after spike`: 风险峰值后若干 step 内 validation drop 的统计。

### 13.4 消融实验

| Variant | 目的 |
|---|---|
| CASA without Fisher metric | 验证 Fisher 几何是否必要 |
| CASA with Euclidean projection | 验证 metric choice 的影响 |
| CASA with constant budget | 验证 risk-adaptive budget 是否必要 |
| CASA with raw risk | 验证 `log1p` risk compression 是否必要 |
| CASA with KL-only drift | 验证 sequence-level amplification 是否必要 |
| CASA-layer vs CASA-full | 验证低成本版本是否足够 |
| CASA-k with different k | 验证 drift gradient 计算频率 |
| CASA post-optimizer vs gradient-space | 验证实现方式对 Adam 的影响 |

### 13.5 泛化实验

为了达到顶会标准，至少需要一个额外 domain 或 model scale：

- Math reasoning: GSM8K -> MATH-500 / AIME-style evaluation。
- Code reasoning: code generation 或 LiveCodeBench subset。
- Small model sanity: 1.5B 或 3B。
- Larger model confirmation: 7B 或 14B。

最低可接受路线：7B math 主实验 + 1.5B/3B cheap tau sweep + code 小规模验证。

---

## 14. 预期贡献写法

论文 contributions 可以写成：

1. We identify stale drift amplification as a geometric failure mode in asynchronous LLM reinforcement learning.
2. We propose CASA, a counterfactual alignment method that projects actor updates away from directions that increase behavior-current policy drift.
3. We derive a closed-form Fisher-metric projection with a risk-adaptive alignment budget.
4. We introduce diagnostics for staleness alignment, projection rate, and predicted drift increment.
5. We show CASA reduces KL spikes, lowers seed variance, and improves high-staleness RL performance compared with scalar damping, rollout correction, and gradient-alignment baselines.

---

## 15. 实现建议

### 15.1 新增日志字段

建议新增：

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
casa/fisher_metric_mean
casa/fisher_metric_max
casa/omega
casa/k3_drift
```

### 15.2 默认超参

初始推荐：

```yaml
use_casa: true
casa_mode: layer
casa_drift: k3_kl
casa_use_omega: true
casa_risk_transform: log1p
casa_fisher_ema_decay: 0.95
casa_metric: sqrt_fisher
casa_projection_freq: 1
casa_drift_grad_freq: 1
casa_alignment_cap_base: 0.10
casa_alignment_cap_lambda: 0.20
casa_multi_version_topk: 1
casa_epsilon: 1e-8
```

### 15.3 最小可运行版本

最快 MVP：

1. 先实现 CASA-layer。
2. 使用 K3 drift 作为 $D_B(\theta)$。
3. 使用 log1p risk 计算 alignment cap。
4. 使用 post-optimizer projection，避免 Adam 符号问题。
5. 只在 $\tau = 64$ 下跑 stale baseline、sample correction baseline、CASA-layer 三组，每组 3 seeds。
6. 如果 3 seeds 中 KL spike 和 seed variance 明显下降，再扩大到 5 seeds 和 tau sweep。

---

## 16. 风险与应对

### 风险 1：额外 backward 成本太高

应对：主推 CASA-layer 或 CASA-k。CASA-full 用作 oracle 和机制验证，CASA-layer 作为 practical method。

### 风险 2：projection 过强导致学习变慢

应对：使用 alignment cap，而不是硬要求 $d_B^\top u \le 0$。允许小的正 drift，只在 high-risk 时收紧。

### 风险 3：$d_B$ 噪声太大

应对：对 drift gradient 做 EMA，或者只做 layer-wise aggregation。也可以只在 $q_B$ 超过分位数阈值时计算 $d_B$。

### 风险 4：sample-level correction 已经足够

应对：把 CASA 定位成 complementary update-level control。实验中测试 `K3-RS + CASA` 或 `Geo-RS + CASA`，证明 sample-level correction 后仍有 update-level drift 可控。

### 风险 5：只在单个任务上有效

应对：必须做 staleness scaling 和至少一个额外 domain。否则容易被认为只是对单个 setting 的调参。

---

## 17. 最终路线图

建议把 CASA 作为一个全新的主线 idea：

> Counterfactual alignment for stale-policy updates in asynchronous LLM RL.

短期目标是证明三个现象：

1. stale drift alignment 可以预测 KL spike 或 validation dip。
2. CASA projection 可以显著降低 drift_pred_after、projection 后 KL spike 和 seed 方差。
3. CASA 在 high-staleness tau sweep 中比 scalar damping、sample correction 和 gradient-alignment baseline 退化更慢。

如果这三点成立，论文主张会非常清楚：

> 异步 LLM RL 的关键稳定性瓶颈不是简单的 stale sample presence，而是 actor update 对 stale drift 的 counterfactual amplification；CASA 用 Fisher-metric projection 精准移除这个有害分量。

---

## 18. 参考工作列表

### Classic policy optimization

- Trust Region Policy Optimization, Schulman et al., 2015.
- Proximal Policy Optimization, Schulman et al., 2017.

### Distributed / asynchronous RL

- IMPALA and V-trace, Espeholt et al., 2018.
- Asynchronous RLHF and decoupled PPO-style training for language models.
- AReaL: large-scale asynchronous reinforcement learning for language reasoning.
- A-3PO: asynchronous LLM training with staleness-aware proximal policy approximation.

### Rollout correction in LLM RL systems

- OpenRLHF async training and off-policy correction: TIS, ICEPOP, Seq-Mask-TIS.
- veRL rollout correction: Token-TIS, Seq-TIS, Geo-RS, K3-RS, K3-RS + Token-TIS.

### Gradient projection / geometry

- GAC: gradient alignment control for asynchronous RL training.
- PCGrad and gradient surgery for conflicting gradients.
- GEM and A-GEM for constrained updates in continual learning.
- EWC and Fisher-based parameter sensitivity.
- Natural gradient and K-FAC style Fisher-metric optimization.
