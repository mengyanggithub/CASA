# CASA 复杂方案拆层：逐段逻辑审查与优化版

> 目标：在不修改 `CASA_New_Idea_decoupled_revised_final.md` 和原始拆层稿的前提下，对“CASA 复杂方案拆层”进行逻辑审查、符号修正和表达优化。本文把 CASA 拆成：概念内核、最小算法、默认实现、增强组件、系统扩展和论文实验包，避免读者把所有工程旋钮都误解成 CASA 的必要定义。

---

## 0. 本次审查后的关键修订

这版相对上一版拆层稿，主要修正了以下逻辑点：

1. **避免符号冲突。** 上一版用 $a_B$ 表示 amplification score，但原方案中 $a_B$ 已用于 alignment cap。本文统一把一阶放大分数写成 $m_B(u)$，把 alignment cap 保留为 $a_B$。
2. **区分“CASA principle”和“paper-safe instantiation”。** 抽象 CASA 不依赖 Huberized K3；但论文主方法最好使用 Huberized K3，因为它修正了 clipped K3 在 positive tail 上的梯度符号问题。
3. **严格投影公式使用 branch，而不是 denominator 加 epsilon。** 数值实现可以 guard，但理论表述必须使用 $H_B>\epsilon_H$ 的分支，避免声称近似公式给出严格可行解。
4. **澄清 budget 的语义。** $b_B$ 是基于原始 proposed update $u_0$ 定义的 absolute drift budget；它约束 $d_B^\top u^\star\le b_B$，不等价于保证最终 normalized alignment $A_B(u^\star)\le a_B$。
5. **修正 layer-wise budget 的说法。** Layer local budget 不等价于 full global projection；但在所有层都被约束、且 local budget 采用同一个 cap 时，通常可通过 Cauchy-Schwarz 得到全局可行性。它的问题不是“完全没有全局控制”，而是“不等价于 full projection，且可能更保守”。
6. **强化 Fisher 命名边界。** 用 score-gradient second moment 时可称 diagonal Fisher estimate；用 actor-loss gradient EMA 时应称 Fisher-like optimizer sensitivity metric。主文推荐统一写成 Fisher-derived metric。
7. **明确 CASA-k 的理论边界。** CASA-k 复用 EMA drift direction，因此是 amortized / approximate control，不继承 per-step exact projection 的一阶保证。
8. **把实验包从算法本体中剥离。** Diagnostics、tau sweep、domain generalization 和 ablation matrix 是论文说服力的一部分，不是 CASA 的定义。

---

## 1. 总判断：复杂的是“叠加层”，不是核心 idea

当前 CASA 方案的核心并不复杂。真正的核心只有一句话：

> 给定 stale batch 诱导出的 behavior-current drift direction，判断原始 actor update 是否会沿该方向继续推远；如果会超过预算，则把 update 投影到安全半空间。

也就是说，CASA 的本体是一个 **update-level stale drift projection principle**。它不是一套固定的 sample filtering 规则，也不是把 KL proxy 加进 loss 的 regularization。它关心的是：当前这一步 optimizer proposed delta 是否会 counterfactually amplify stale drift。

方案显得复杂，是因为原始文档同时包含了很多不同层级的内容：

| 层级 | 内容 | 是否是 CASA 定义本身 |
|---|---|---|
| 概念内核 | update 是否放大 stale drift | 是 |
| 最小算法 | drift gradient + 半空间投影 | 是 |
| 数值安全 | Huberized K3、strict denominator branch | 推荐进入主方法，但不是抽象定义 |
| 几何增强 | Fisher-derived metric | 默认实现，不是抽象定义 |
| 预算控制 | risk-adaptive budget、log1p compression、$\Omega_B$ | 默认/增强组件，不是核心定义 |
| 工程实现 | post-optimizer projection、CASA-layer、CASA-k | 实现层，不是核心定义 |
| 系统扩展 | multi-version constraints、top-k active set | appendix / system layer |
| 论文包 | diagnostics、tau sweep、ablation matrix | paper package |

因此，优化后的叙事应当是：

> CASA 是一个简单的 update-level projection principle；Huberized K3、Fisher-derived metric、risk-adaptive budget、CASA-layer 和 multi-version constraints 是让这个 principle 在异步 LLM RL 中更稳定、更可扩展、更容易验证的分层实现。

---

## 2. 判断一个组件是否属于 CASA 核心的标准

一个组件是否属于 CASA core，可以用三个问题判断。

### 2.1 删除它后，CASA 还能否回答核心问题？

核心问题是：

> 这一步 actor update 是否会继续放大当前 policy 与 behavior policy 之间的 stale drift？

如果删除某个组件后仍能回答这个问题，它就不是不可删除的内核。

例如：

- 删除 Fisher-derived metric 后，还可以用 Euclidean projection。
- 删除 risk-adaptive budget 后，还可以用 $b=0$ 或 constant budget。
- 删除 $\Omega_B$ 后，还可以用 token-level drift 判断 update-level amplification。
- 删除 multi-version extension 后，还可以处理单 behavior policy 的 stale batch。
- 删除 CASA-k 后，还可以做 exact per-step projection。

这些组件不是无用，而是层级不同。

### 2.2 删除它后，CASA 还能否执行“投影掉 stale-amplifying component”？

CASA 的关键动作是：

$$u^\star=\operatorname{Proj}(u_0)$$

其中基本约束是：

$$d_B^\top u\le b_B$$

因此，真正的算法本体至少需要参与以下对象之一：

- drift objective $D_B$。
- drift direction $d_B=\nabla_\theta D_B(\theta)$。
- proposed update $u_0$。
- drift budget $b_B$。
- projection geometry $M$。

如果某个组件不参与这些对象，它通常属于诊断、实验或系统包装。

### 2.3 删除它后，最小论文 claim 是否仍成立？

CASA 的最小 claim 是：

> We control the first-order stale drift increment of the actor update by projecting away the stale-drift-amplifying component.

为了这个 claim，必须有：

1. 一个 fixed-batch empirical drift proxy $D_B(\theta)$。
2. 它的梯度 $d_B=\nabla_\theta D_B(\theta)$。
3. 原始 proposed update $u_0$。
4. 一阶放大分数 $m_B(u_0)=d_B^\top u_0$。
5. 半空间约束 $d_B^\top u\le b_B$。
6. 最小扰动投影。

除此之外的组件，都应被解释成让方法更稳、更便宜、更强或更好写论文的增强件。

---

## 3. CASA-minimal 是什么？

### 3.1 一句话定义

**CASA-minimal** 是：

> 在固定 stale batch 上构造 behavior-current drift gradient $d_B$，检查原始 actor update $u_0$ 是否满足 $d_B^\top u_0\le b$；如果不满足，则把 $u_0$ 以最小扰动方式投影到该半空间。

最小形式可以写成 Euclidean projection：

$$u^\star=\arg\min_u \frac{1}{2}\|u-u_0\|_2^2$$

约束为：

$$d_B^\top u\le b$$

令：

$$m_B(u_0)=d_B^\top u_0$$

若 $m_B(u_0)\le b$，则：

$$u^\star=u_0$$

若 $m_B(u_0)>b$ 且 $\|d_B\|_2^2>\epsilon_H$，则：

$$\alpha=\frac{m_B(u_0)-b}{\|d_B\|_2^2}$$

$$u^\star=u_0-\alpha d_B$$

这就是最小 CASA。它不需要 Fisher-derived metric，不需要 $\Omega_B$，不需要 risk-adaptive budget，不需要 layer-wise，不需要 multi-version，也不需要 CASA-k。

### 3.2 两种“minimal”的区分

为了避免写作混乱，建议区分两个版本：

| 名称 | 含义 | 用途 |
|---|---|---|
| Conceptual minimal | 任意合理 fixed-batch drift proxy + Euclidean projection + fixed budget | 解释 CASA 的抽象原则 |
| Paper minimal | Huberized K3 drift + Euclidean projection + $b=0$ 或 fixed budget + post-optimizer delta | 最小可运行实验和 ablation |

抽象上，CASA 不绑定 Huberized K3。论文中，最小实验最好仍使用 Huberized K3，因为它让 drift gradient 的 tail 行为更可信。

---

## 4. CASA-minimal 的必要组成

### 4.1 输入

CASA-minimal 需要以下输入：

| 对象 | 含义 | 是否必要 |
|---|---|---|
| stale batch $B$ | 由旧 behavior policy 生成的训练 batch | 必要 |
| behavior log-prob | 生成 batch 时的 $\log\pi_b(a_t\mid h_t)$ | 必要 |
| current log-prob | 当前 actor 的 $\log\pi_\theta(a_t\mid h_t)$ | 必要 |
| proposed update $u_0$ | optimizer 原本准备施加的参数位移 | 必要 |
| drift proxy $D_B$ | fixed-batch behavior-current drift objective | 必要 |
| drift budget $b$ | 允许的一阶 drift increment | 必要，可设为 0 或常数 |

这里最容易被误解的是 $u_0$。CASA 控制的是**实际参数位移**，不是抽象 loss，也不是裸梯度。因此在 Adam、AdamW、Adafactor 下，最好把 $u_0$ 理解成 optimizer proposed parameter delta。

### 4.2 fixed-batch drift proxy

最小方法只要求存在一个 fixed-batch drift proxy：

$$D_B(\theta)$$

它用于描述当前 policy 与 behavior policy 在 stale batch 上的偏离。它不需要是完整自回归 sequence KL 的无偏梯度估计；它只需要作为 fixed-context、fixed-token 上的一阶控制目标。

原方案推荐使用 Huberized K3：

$$D_B^\star(\theta)=\frac{1}{N_B}\sum_{t\in B}\psi_c(r_t(\theta))$$

其中：

$$r_t(\theta)=\log\pi_\theta(a_t\mid h_t)-\log\pi_b(a_t\mid h_t)$$

以及：

$$\psi_c'(r)=\exp(\operatorname{clip}(r,-c,c))-1$$

但从“CASA principle”的角度，核心不是这个具体 potential，而是有一个 drift direction：

$$d_B=\nabla_\theta D_B(\theta)$$

并用它判断 update 是否扩大 stale drift。

### 4.3 drift gradient

CASA-minimal 的核心向量是：

$$d_B=\nabla_\theta D_B(\theta)$$

它给出 fixed stale batch 上 behavior-current drift 增长最快的方向。

如果使用 Huberized K3，则：

$$d_B^\star=\frac{1}{N_B}\sum_{t\in B}\left[\exp(\operatorname{clip}(r_t(\theta),-c,c))-1\right]\nabla_\theta\log\pi_\theta(a_t\mid h_t)$$

直觉是：

- 当某个 stale token 当前已经比 behavior policy 更高概率时，继续提高它的 log-prob 会增加 drift。
- 当某个 stale token 当前已经比 behavior policy 更低概率时，继续降低它的 log-prob 也会增加 drift。
- $d_B^\top u_0$ 正是在估计这一步 update 是否继续沿这些偏离方向前进。

### 4.4 amplification score

给定原始 update $u_0$，CASA-minimal 计算：

$$m_B(u_0)=d_B^\top u_0$$

如果：

$$m_B(u_0)>0$$

说明在一阶近似下，这一步 update 会增加 fixed-batch drift。

如果使用非零 budget，则触发条件是：

$$m_B(u_0)>b$$

其中 $b$ 可以是 0、小常数，或由风险控制器给出的阈值。

这里不要把 $m_B(u_0)$ 写成 $a_B$，因为 $a_B$ 在原方案中已经表示 alignment cap。

### 4.5 安全半空间

CASA-minimal 的安全集合是一个半空间：

$$\mathcal U_B=\{u:d_B^\top u\le b\}$$

这一步是 CASA 和 KL penalty / scalar damping 的本质区别。CASA 不把 $D_B$ 加进 loss 里持续惩罚，也不把所有更新统一缩小，而是只约束当前 update 对 drift 的一阶影响。

### 4.6 最小扰动投影

最小形式使用 Euclidean 投影：

$$u^\star=\arg\min_{u\in\mathcal U_B}\frac{1}{2}\|u-u_0\|_2^2$$

如果 $u_0$ 已经安全，则不改变：

$$u^\star=u_0$$

如果 $u_0$ 不安全，则只移除沿 $d_B$ 的超预算分量：

$$u^\star=u_0-\frac{d_B^\top u_0-b}{\|d_B\|_2^2}d_B$$

这就是 CASA-minimal 的全部算法。

---

## 5. CASA-minimal 伪代码

```text
Input:
  stale batch B
  behavior log-probs logp_b
  current actor parameters theta
  proposed optimizer update u0
  drift budget b >= 0

Step 1: Compute current log-probs logp_theta on B.
Step 2: Compute fixed-batch drift D_B(theta).
Step 3: Compute drift gradient d_B = grad_theta D_B(theta).
Step 4: Compute m = dot(d_B, u0).
Step 5: If m <= b:
          u_star = u0
        Else:
          H = dot(d_B, d_B)
          If H <= eps_H:
            u_star = u0
            log denominator_skip
          Else:
            alpha = (m - b) / H
            u_star = u0 - alpha * d_B
Step 6: Apply theta <- theta + u_star.
```

这个算法已经完整体现 CASA 的三个本质：

1. **Counterfactual**：看的是如果执行 $u_0$，drift 会不会变大。
2. **Alignment-based**：风险来自 $d_B^\top u_0$，不是只来自 batch 静态 stale 程度。
3. **Projection-based**：只移除违反约束的分量，而不是全局 damping。

---

## 6. CASA-minimal 不包含什么？

CASA-minimal 不包含以下内容：

| 组件 | 为什么不是 minimal core |
|---|---|
| Huberized K3 的具体形式 | 推荐用于论文版本，但 CASA 抽象上只需要合理的 drift proxy |
| Fisher-derived metric | 改善投影几何；令 $M=I$ 时 CASA 仍然成立 |
| sqrt-Fisher normalization | 数值稳定和尺度控制，不是核心思想 |
| risk-adaptive budget | 改善保守性，不是投影机制本身 |
| $\Omega_B$ | sequence-level risk modifier，不是 update-level drift direction 的必要条件 |
| log1p risk compression | 控制 heavy-tail risk，不改变投影结构 |
| post-optimizer projection | Adam 系优化器下强烈推荐，但不是数学定义 |
| CASA-layer | 降成本近似，不是 CASA principle |
| CASA-full | full projection 是一种实现，不是唯一实现 |
| CASA-k | amortized / approximate 版本，不是 exact per-step core |
| multi-version constraints | 异步系统扩展，不是单 batch CASA 的必要条件 |
| diagnostics | 用来证明机制，不是算法本体 |
| staleness tau sweep | 用来证明论文 claim，不是方法本身 |

这张表的重点是：不要让读者以为这些组件全都是 CASA 的必要定义。

---

## 7. 推荐的层级命名

### 7.1 L0：CASA conceptual core

**用途**：intro、method overview、talk slide。

核心句子：

> CASA controls whether the proposed actor update counterfactually amplifies stale behavior-current drift.

包含：

- fixed-batch drift proxy $D_B$。
- drift direction $d_B$。
- amplification score $m_B(u_0)=d_B^\top u_0$。
- safe half-space $d_B^\top u\le b$。
- minimal projection。

不包含：

- 具体 K3 形式。
- Fisher-derived metric。
- adaptive budget。
- layer-wise。
- multi-version。

### 7.2 L1：CASA-minimal

**用途**：最小算法、最小 ablation、proof-of-concept。

建议定义：

- drift：Huberized K3 或一个 fixed-batch valid drift proxy。
- metric：Euclidean。
- budget：$b=0$ 或 small constant。
- implementation：post-optimizer delta，如果使用 Adam；SGD 可直接 projection update。
- version：single behavior policy。

推荐写法：

> CASA-minimal uses a fixed-batch drift gradient and Euclidean half-space projection with a fixed budget.

它是最容易解释的版本，也是最适合验证核心机制的版本。

### 7.3 L2：CASA-default

**用途**：主实验默认实现。

建议定义：

- drift：Huberized K3。
- metric：sqrt-Fisher-derived diagonal metric。
- budget：risk-adaptive alignment budget。
- implementation：post-optimizer projection。
- scalability：CASA-layer。
- version：single-version or top-1 behavior version。

推荐写法：

> Our default implementation is CASA-layer with Huberized K3 drift, a sqrt-Fisher-derived diagonal metric, and a risk-adaptive alignment budget applied to post-optimizer parameter deltas.

这个版本比 minimal 多，但仍然可以作为论文主方法，因为它代表实际可落地的默认配置。

### 7.4 L3：CASA-enhanced

**用途**：ablation、appendix、stronger implementation。

包含：

- sequence-level amplification $\Omega_B$。
- log1p compressed risk。
- global layer budget allocation。
- score-gradient Fisher vs actor-gradient Fisher-like metric 的实现比较。
- strict denominator branch 的理论/实现一致性说明。
- CASA-full oracle。

这些组件用于提高稳定性或证明设计选择合理，但不应该在第一眼就压到读者面前。

### 7.5 L4：CASA-system / appendix

**用途**：异步大系统、扩展章节、future work 或 appendix。

包含：

- multi-version constraints。
- top-k high-risk versions。
- active-set small QP。
- CASA-k / EMA drift gradient。
- sparse or periodic projection。
- domain generalization and large-scale training details。

这些内容能增强系统完整性，但会明显增加主文复杂度。除非论文主打 multi-version asynchronous system，否则不建议作为主算法展开。

---

## 8. 增强组件逐项审查

### 8.1 Huberized K3 drift

**层级**：L1 / L2。

**作用**：定义 fixed-batch drift potential，使其在中心区域保留 K3 / KL proxy 的含义，并在 log-ratio tail 上保持正确一阶方向。

**它解决的问题**：旧的 clipped 写法只裁剪指数项，不裁剪线性项。当 positive log-ratio 超过阈值时，梯度符号可能反过来，使得“继续增大 positive tail”被 proxy 误认为是在降低风险。Huberized K3 修正这一点。

**为什么它不是抽象核心**：CASA 抽象上只要求一个可微 drift proxy 和对应 gradient。理论上可以换成其他 fixed-batch drift objective。

**为什么它应该进入主方法**：虽然不是抽象核心，但它让 $d_B$ 的一阶方向更可信。没有它，审稿人很容易质疑 drift gradient 在 tail 区域的方向是否正确。

**建议定位**：

> Huberized K3 is not the philosophical core of CASA, but it is the paper-safe instantiation of the drift proxy.

### 8.2 Euclidean metric vs Fisher-derived metric

**层级**：Euclidean 属于 L1；Fisher-derived metric 属于 L2。

CASA-minimal 可以使用：

$$\|u-u_0\|_2^2$$

完整方案使用：

$$\|u-u_0\|_M^2$$

其中 $M$ 是 diagonal Fisher-derived metric。

**Fisher-derived metric 的作用**：定义“最小扰动”时，不同参数方向的代价不同。策略敏感方向上的改动更贵，不敏感方向上的改动更便宜。

**它解决的问题**：Euclidean projection 在大模型参数空间里不一定是最合理的几何。某些参数方向的微小变化可能引发较大 policy distribution shift，另一些方向则影响较小。Fisher-derived metric 让投影更接近 policy-sensitive space。

**为什么它不是 minimal core**：即使用 $M=I$，CASA 仍然是 CASA。它仍然会检测 $d_B^\top u_0$，并投影掉 stale-amplifying component。

**建议定位**：

- Main idea：半空间投影。
- Main implementation：Fisher-derived diagonal metric。
- Ablation：Euclidean vs Fisher-derived。

### 8.3 Fisher 命名边界

**层级**：L2 / 写作严谨性。

如果 $F_i$ 来自 score gradient second moment：

$$F_i^{\mathrm{score}}\leftarrow \beta F_i^{\mathrm{score}}+(1-\beta)\frac{1}{N_B}\sum_{t\in B}(\nabla_{\theta_i}\log\pi_\theta(a_t\mid h_t))^2$$

可以称为 diagonal Fisher estimate。

如果实现中用 actor loss gradient 的平方：

$$\widehat F_i\leftarrow \beta \widehat F_i+(1-\beta)g_{\mathrm{actor},i}^2$$

则应称为 Fisher-like optimizer sensitivity second moment，而不是严格 Fisher。原因是 PPO / GRPO actor gradient 通常包含 advantage、clip mask、loss weighting 等因素，不等价于 score-gradient Fisher。

**建议定位**：主文统一使用 Fisher-derived metric；实现说明里再区分 score-gradient source 和 actor-gradient source。

### 8.4 strict projection denominator branch

**层级**：L2 / L3。

完整方案中不建议把理论闭式解写成：

$$\alpha=\frac{\max(0,d_B^\top u_0-b)}{d_B^\top M^{-1}d_B+\epsilon}$$

作为严格投影公式。加入 denominator epsilon 后，激活约束时通常只能得到近似可行解。

更严格的写法是：

- 若 $d_B^\top u_0\le b$，则 $\alpha=0$。
- 若 $d_B^\top u_0>b$ 且 $H_B>\epsilon_H$，则：

$$\alpha=\frac{d_B^\top u_0-b}{H_B}$$

其中：

$$H_B=d_B^\top M^{-1}d_B$$

- 若 $H_B\le\epsilon_H$，则跳过投影或记录 denominator skip。

**它解决的问题**：避免理论 claim 和实现近似之间不一致。

**为什么它不是 core**：它是数值和写作严谨性问题，不改变 CASA 的算法思想。

**建议定位**：主文理论公式用 strict branch；实现细节里说明 denominator guard。

### 8.5 risk-adaptive alignment budget

**层级**：L2 / L3。

CASA-minimal 可以设：

$$b=0$$

或设一个固定常数：

$$b=b_0$$

完整方案使用：

$$b_B=a_B\sqrt{u_0^\top Mu_0}\sqrt{d_B^\top M^{-1}d_B}$$

其中 $a_B$ 根据 stale risk 自适应变化。

**它解决的问题**：硬性要求 $d_B^\top u\le0$ 可能过于保守。低风险 batch 可以允许少量正 alignment；高风险 batch 才需要更强投影。

**为什么它不是 minimal core**：即使使用 $b=0$，CASA 仍然可以运行，而且更容易解释。

**关键 caveat**：$b_B$ 是基于原始 $u_0$ 定义的 absolute drift budget。它约束的是：

$$d_B^\top u^\star\le b_B$$

它不严格保证：

$$A_B(u^\star)\le a_B$$

因为 $A_B(u^\star)$ 的分母依赖 $u^\star$。

**建议定位**：

> Risk-adaptive budget is a conservativeness controller, not the definition of CASA.

实验上应做：

- CASA with zero budget。
- CASA with constant budget。
- CASA with risk-adaptive budget。

这样可以证明 budget controller 的增益，而不是把它和 CASA 核心混在一起。

### 8.6 sequence-level amplification $\Omega_B$

**层级**：L3。

$\Omega_B$ 用 length-normalized sequence ratio 的二阶矩 proxy 强化 batch-level stale risk：

$$s_B=D_B^\star\Omega_B$$

**它解决的问题**：token-level drift 可能低估 sequence-level importance-ratio tail，尤其是长 response 或局部 token 偏移组合成 sequence-level 偏移时。

**为什么它不是 core**：CASA 的实际约束仍然作用在：

$$d_B^{\star\top}u$$

而不是直接约束 $\Omega_B$。$\Omega_B$ 只影响 budget 的松紧，不决定 stale drift direction。

**建议定位**：

- 主算法可以先不强调 $\Omega_B$。
- 默认实现可以打开，但写作上称为 risk modifier。
- 消融中验证是否有用。
- 如果效果不明显，可以降级为 optional component。

### 8.7 log1p risk compression

**层级**：L3。

完整方案使用：

$$q_B=\log(1+\max(0,\operatorname{sg}[s_B]))$$

**它解决的问题**：raw stale risk 可能 heavy-tailed。如果直接用 raw risk 控制 budget，可能导致投影过强、训练变慢或不稳定。

**为什么它不是 core**：它只改变 budget controller 的数值曲线，不改变 drift direction 或投影结构。

**建议定位**：作为 risk controller 的稳定化技巧，在 ablation 里比较 raw risk vs log1p risk。

### 8.8 post-optimizer projection

**层级**：L2。

**作用**：把 CASA 应用到 optimizer 实际产生的 parameter delta，而不是裸梯度。

流程是：

1. 在 update 前保存参数 $\theta$。
2. 正常计算 actor loss 和 drift gradient。
3. 让 optimizer 临时 step，得到 $\theta_{\mathrm{tmp}}$。
4. 定义：

$$u_0=\theta_{\mathrm{tmp}}-\theta$$

5. 恢复参数到 $\theta$。
6. 对 $u_0$ 做 CASA projection。
7. 应用：

$$\theta\leftarrow\theta+u^\star$$

**它解决的问题**：Adam / AdamW / Adafactor 下，裸梯度和实际参数更新不是同一个方向。若在 gradient space 做 projection，理论上约束的是近似对象。

**为什么它不是数学 core**：SGD 下可以直接对 $u_0=-\eta g$ 投影；post-optimizer projection 是为了让现代 optimizer 下语义更清楚。

**实现 caveat**：临时 optimizer step 会更新 moments、step count 和 weight decay 相关状态。推荐保留 optimizer state，只恢复 parameter tensor，再应用 projected delta；若要完全避免状态副作用，则使用 functional optimizer 显式计算 $u_0$ 和新 optimizer state。

**建议定位**：主实现推荐项。不是“CASA 的定义”，但最好作为默认实现写清楚。

### 8.9 CASA-layer

**层级**：L2。

**作用**：按 layer 或 parameter group 做局部投影，降低 full-vector projection 的内存、通信和实现复杂度。

局部形式是：

$$u_l^\star=u_l-\alpha_lM_l^{-1}d_l$$

**它解决的问题**：CASA-full 在大模型分布式训练中可能需要额外存储、同步或聚合完整 $d_B$ 和 $u_0$。Layer-wise projection 更适合作为 practical default。

**为什么它不是 core**：它是对 full projection 的工程实现或近似。CASA 的定义来自半空间投影，而不是来自 layer-wise 分解。

**建议定位**：

- 主实验默认实现：CASA-layer。
- 机制验证或小规模 oracle：CASA-full。
- 消融：CASA-layer local budget vs global allocated budget vs CASA-full。

### 8.10 global layer budget allocation

**层级**：L3。

若希望 layer-wise 约束推出全局约束，可以分配 layer budget，使得：

$$\sum_l b_l\le b_B$$

并要求每层满足：

$$d_l^\top u_l^\star\le b_l$$

则可推出：

$$d_B^\top u^\star=\sum_l d_l^\top u_l^\star\le \sum_l b_l\le b_B$$

一种 global allocated budget 是：

$$b_l=\omega_l b_B$$

其中：

$$\omega_l=\frac{\sqrt{u_l^\top M_lu_l}\sqrt{d_l^\top M_l^{-1}d_l}}{\sum_k\sqrt{u_k^\top M_ku_k}\sqrt{d_k^\top M_k^{-1}d_k}+\epsilon}$$

**重要修正**：如果每层直接使用 local budget：

$$b_l=a_B\sqrt{u_l^\top M_lu_l}\sqrt{d_l^\top M_l^{-1}d_l}$$

在所有层都被覆盖、且使用同一个 $a_B$ 的情况下，由 Cauchy-Schwarz 通常有：

$$\sum_l b_l\le a_B\sqrt{\sum_l u_l^\top M_lu_l}\sqrt{\sum_l d_l^\top M_l^{-1}d_l}=b_B$$

因此 local budget 也可能推出全局可行性。它的问题不是“不能控制全局约束”，而是：

1. 它不等价于 full global projection。
2. 它会施加每层独立约束，可能比 full projection 更保守。
3. 在分布式实现、参数子集、冻结层、LoRA adapter 或部分 group 投影时，需要重新检查是否覆盖全部 $u,d,M$ 分量。

**建议定位**：增强实现或 ablation，不要放在一开始讲。

### 8.11 CASA-full

**层级**：L1 / L2 的 full-vector realization，也可作为 L3 oracle。

**作用**：在完整参数向量上做一次全局半空间投影，是最接近数学定义的实现。

**它解决的问题**：提供 clean oracle，验证 layer-wise 近似是否偏离 full projection。

**为什么不一定作为默认**：在大模型分布式训练里，完整向量的存储、通信、聚合和 functional optimizer 处理成本更高。

**建议定位**：

- 小模型或短跑中作为 oracle。
- 主实验重点展示 CASA-layer。
- Appendix 比较 CASA-full vs CASA-layer。

### 8.12 CASA-k

**层级**：L4。

**作用**：每 $k$ 个 step 计算一次 $d_B$，其余 step 复用 drift gradient EMA：

$$\bar d\leftarrow\gamma\bar d+(1-\gamma)d_B$$

投影时用 $\bar d$ 替代当前 batch 的 $d_B$。

**它解决的问题**：额外 backward 成本太高。

**为什么它不是 core**：它不再是 exact per-step fixed-batch control，而是 amortized / approximate control。

**建议定位**：scalability extension，不建议作为主算法起点。

### 8.13 multi-version constraints

**层级**：L4。

**作用**：处理一个 batch 混合多个 rollout behavior version 的情况。

单 version 约束是：

$$d_B^\top u\le b_B$$

multi-version 约束变成：

$$d_v^\top u\le b_v\quad\text{for all }v\in\mathcal V$$

**它解决的问题**：真实异步系统中 batch 可能来自多个旧 policy version，不是单一 behavior policy。

**为什么它不是 core**：单 version CASA 已经完整表达了 update-level stale drift control。multi-version 会把读者注意力转移到 active-set QP、top-k constraints 和系统实现上。

**建议定位**：appendix 或 system extension。除非论文主打 multi-version asynchronous system，否则不放主方法核心。

### 8.14 diagnostics

**层级**：paper package。

包括：

- `staleness_alignment`
- `alignment_cap`
- `projection_rate`
- `projection_strength`
- `drift_pred_before`
- `drift_pred_after`
- `huber_k3_drift`
- `omega`
- `risk_log1p`
- `KL spike count`
- `validation dip after spike`

**它解决的问题**：证明 CASA 不是黑盒 trick，而是在实际降低 predicted drift increment、KL spike 和 seed variance。

**为什么它不是 core**：没有这些日志，算法仍然能运行。但没有这些日志，论文说服力会弱很多。

**建议定位**：实验 section 的机制分析。

---

## 9. 当前 final 方案各章节的推荐归类

| 原方案章节 | 内容 | 推荐归类 | 审查意见 |
|---|---|---|---|
| 1. 一句话 idea | Counterfactual alignment 主张 | L0 | 逻辑正确，保留 |
| 2. 为什么有潜力 | paper motivation | L0 / paper story | 逻辑正确，但避免过早列太多组件 |
| 3. 问题定义 | log-ratio、Huberized K3、$\Omega_B$ | L1 + L3 | 建议先讲 drift，再把 $\Omega_B$ 标成 risk modifier |
| 4. stale drift amplification | $d_B^\top u$ 核心几何 | L0 / L1 | 是最核心章节，应提前突出 |
| 5. Fisher-derived metric | 投影几何增强 | L2 | 命名应坚持 Fisher-derived |
| 6. 约束投影 | CASA 核心投影 | L1 / L2 | 公式要用 strict branch |
| 7. risk-adaptive budget | 保守性控制器 | L2 / L3 | 明确它是 absolute drift budget |
| 8. Multi-version extension | 多 behavior version 扩展 | L4 / appendix | 不应放主算法核心 |
| 9. 算法流程 | full、layer、k 三种实现 | L2 / L4 | 主文只保留 default，其他放扩展 |
| 10. 推荐实现方式 | post-optimizer projection | L2 | 推荐进入主实现 |
| 11. 理论命题 | linearized control、最小扰动、smoothness | L1 / L2 / appendix | 只 claim linearized control |
| 12. 类似工作关系 | related work | paper package | 逻辑正确，注意 GAC 是很近的 baseline |
| 13. 实验设计 | 主实验、tau sweep、机制图、消融 | paper package | 应分阶段执行，不要一开始全跑 |
| 14. 贡献写法 | contribution framing | paper package | 把 risk-adaptive budget 从核心 claim 降为 default design 更稳 |
| 15. 实现建议 | logging、default hyperparams、MVP | L2 / engineering | MVP 不宜一开始包含所有增强项 |
| 16. 风险与应对 | reviewer / project risk | planning | 逻辑正确 |
| 17. 路线图 | research milestones | planning | 逻辑正确 |
| 18. 参考工作 | bibliography | paper package | 已做外部核对，建议标明日期/版本 |

---

## 10. 推荐主文结构：不要把所有层同时展开

### 10.1 Method overview 只讲 L0

先用三句话讲清楚：

1. Stale batch induces a behavior-current drift objective $D_B$。
2. The proposed update $u_0$ is risky only if $m_B(u_0)=d_B^\top u_0$ is positive or above budget。
3. CASA projects $u_0$ to the safe half-space with minimum distortion。

这一部分不要讲：

- $\Omega_B$。
- CASA-k。
- multi-version。
- layer budget allocation。
- full ablation matrix。

### 10.2 Main algorithm 讲 L1 / L2

主算法建议包含：

- Huberized K3 drift。
- $d_B^\star$。
- Fisher-derived metric projection。
- risk-adaptive budget。
- post-optimizer projection。
- CASA-layer as default implementation。

但要明确：

> These are our default instantiations; the CASA principle itself is the update-level drift projection.

### 10.3 Extensions 放 L3 / L4

以下内容建议放后面或 appendix：

- $\Omega_B$ 的详细推导。
- multi-version active-set projection。
- CASA-k。
- global layer budget allocation proof。
- strict denominator vs epsilon implementation。

### 10.4 Experiments 分成三组

不要一上来展示巨大矩阵。先分成三组：

1. **Core phenomenon**：$m_B(u_0)=d_B^\top u_0$ 是否预测 KL spike / validation dip。
2. **Main effectiveness**：CASA-default 是否降低 spike、variance、high-staleness degradation。
3. **Component ablations**：Fisher、budget、$\Omega_B$、layer-wise、CASA-k 分别贡献多少。

---

## 11. 推荐的最小实验阶梯

### 11.1 阶梯 0：stale baseline

目标：证明 stale setting 下存在 instability。

记录：

- actor KL spike。
- validation dip。
- importance ratio tail。
- seed variance。
- $m_B(u_0)=d_B^\top u_0$ 的时间序列。

### 11.2 阶梯 1：CASA-minimal

配置：

- Huberized K3 drift。
- Euclidean projection。
- fixed budget，先用 $b=0$ 或 small constant。
- post-optimizer delta。
- single-version。

目标：验证最小投影机制是否已经能降低：

- `drift_pred_after`
- KL spike count
- seed variance

如果 CASA-minimal 已经有效，说明核心 idea 成立。

### 11.3 阶梯 2：+ Fisher-derived metric

配置：

- 把 Euclidean projection 替换成 sqrt-Fisher-derived metric。

目标：验证 policy-sensitive geometry 是否带来更好的 reward / stability trade-off。

预期：

- projection strength 更合理。
- validation accuracy drop 更小。
- 同等 spike reduction 下学习速度更好。

### 11.4 阶梯 3：+ risk-adaptive budget

配置：

- constant budget 换成 risk-adaptive budget。

目标：验证 adaptive controller 是否减少过度保守。

预期：

- 低风险阶段 projection rate 下降。
- 高风险阶段 projection 更强。
- 最终 accuracy 更好或训练更稳定。

### 11.5 阶梯 4：+ sequence-level $\Omega_B$

配置：

- risk 使用 $D_B^\star\Omega_B$。

目标：验证 sequence-level tail 是否真的影响 KL spike 或 validation dip。

预期：

- 在长 response 或 high-staleness 下更有用。
- 如果效果不明显，可以降级为 optional component。

### 11.6 阶梯 5：CASA-layer vs CASA-full

目标：验证 practical default 是否足够接近 full projection。

比较：

- CASA-full。
- CASA-layer local budget。
- CASA-layer global allocated budget。

预期：

- CASA-layer 成本低。
- CASA-full 机制更干净。
- global allocated budget 或 carefully checked local budget 更容易解释全局约束。

### 11.7 阶梯 6：CASA-k / multi-version

目标：验证 system-level extension，而不是证明 core idea。

建议放在后期或 appendix。

---

## 12. 论文里的版本命名建议

### 12.1 CASA-principle

定义：

> Update-level stale drift alignment control.

用途：

- Intro。
- Method overview。
- 口头表达。

### 12.2 CASA-minimal

定义：

> Fixed-batch drift gradient + Euclidean half-space projection + fixed budget.

用途：

- 解释核心思想。
- 最小消融。
- 机制验证。

### 12.3 CASA-default

定义：

> Huberized K3 drift + sqrt-Fisher-derived metric + risk-adaptive budget + post-optimizer CASA-layer.

用途：

- 主实验。
- 和 baselines 对比。
- 默认推荐实现。

### 12.4 CASA-full

定义：

> Full-parameter Fisher-derived projection using the current batch drift gradient.

用途：

- oracle。
- 小模型验证。
- 和 layer-wise 近似对比。

### 12.5 CASA-k

定义：

> Amortized CASA that reuses an EMA drift direction for several updates.

用途：

- 大模型 scale。
- 成本敏感训练。
- appendix extension。

### 12.6 CASA-mv

定义：

> Multi-version CASA with one constraint per behavior policy version or top-k risky versions.

用途：

- 真正 multi-version asynchronous system。
- appendix / system extension。

---

## 13. 主文应该怎么压缩当前复杂方案？

### 13.1 主文方法部分建议只保留

1. fixed-batch Huberized K3 drift。
2. stale drift gradient $d_B^\star$。
3. amplification score $m_B(u_0)=d_B^{\star\top}u_0$。
4. half-space constraint $d_B^{\star\top}u\le b_B$。
5. Fisher-derived projection closed form。
6. risk-adaptive budget 的简单定义。
7. CASA-layer default implementation。

### 13.2 主文不要一开始展开

1. multi-version active set。
2. CASA-k。
3. 所有 diagnostics 的完整列表。
4. 所有 ablation matrix。
5. full sequence likelihood ratio 的复杂讨论。
6. denominator epsilon vs strict branch 的实现细节。
7. score Fisher vs actor-gradient Fisher-like 的全部 caveat。

这些内容可以存在，但位置应靠后。

### 13.3 最强主线叙事

建议主文围绕这个逻辑：

1. 异步 RL 的问题不是 stale data 本身，而是 stale data 上的 update-level drift amplification。
2. CASA 提供一个一阶可诊断量 $m_B(u_0)=d_B^{\star\top}u_0$。
3. 如果这个量超过预算，CASA 以最小扰动投影 update。
4. Fisher-derived metric 和 risk-adaptive budget 是让这个原则在大模型 RL 中更稳的默认实现。
5. Layer-wise post-optimizer projection 是实际系统中的 scalable implementation。

---

## 14. 哪些组件应该作为 ablation，而不是主 claim？

### 14.1 Fisher-derived metric

主 claim 不应是“Fisher-derived metric 一定必要”。更稳妥的 claim 是：

> CASA can be instantiated with different projection metrics; our default Fisher-derived metric improves the stability-performance trade-off.

### 14.2 risk-adaptive budget

主 claim 不应是“adaptive budget 是 CASA 的核心”。更稳妥的 claim 是：

> The budget controller tunes how conservative the projection is under different stale-risk levels.

### 14.3 $\Omega_B$

主 claim 不应是“sequence amplification 是必要组件”。更稳妥的 claim 是：

> Sequence-level amplification is a risk modifier that can improve robustness under long-response or high-staleness regimes.

### 14.4 CASA-layer

主 claim 不应是“CASA 必须 layer-wise”。更稳妥的 claim 是：

> Layer-wise CASA is a scalable implementation of the projection principle and is used as our practical default.

### 14.5 multi-version

主 claim 不应放在主方法里，除非实验主打 multi-version。更稳妥的定位是：

> The same projection view naturally extends to multiple behavior versions via multiple half-space constraints.

---

## 15. 对实现排期的建议

### 15.1 P0：先实现最小可运行 CASA

实现：

- Huberized K3 drift。
- drift backward 得到 $d_B^\star$。
- post-optimizer proposed update $u_0$。
- Euclidean or simple diagonal projection。
- fixed budget。
- 日志：`drift_pred_before`、`drift_pred_after`、`projection_rate`、`projection_strength`。

目标：先验证 $m_B(u_0)=d_B^{\star\top}u_0$ 是否是有用信号。

### 15.2 P1：变成 CASA-default

增加：

- sqrt-Fisher-derived metric。
- risk-adaptive budget。
- CASA-layer。
- strict denominator branch。

目标：成为主实验版本。

### 15.3 P2：增强风险控制

增加：

- $\Omega_B$。
- log1p compression。
- global layer budget allocation 或经过证明的 local budget。

目标：提升 high-staleness 稳定性，并做 ablation。

### 15.4 P3：系统扩展

增加：

- CASA-k。
- multi-version top-k constraints。
- active-set small QP。

目标：降低成本，适配真实异步系统。

---

## 16. 最小理论 claim 应该怎么写？

CASA-minimal 的理论 claim 应该只说一阶控制，不说过强结论。

### 16.1 最小命题

若 $u^\star$ 是以下问题的 exact solution：

$$u^\star=\arg\min_u \frac{1}{2}\|u-u_0\|_M^2$$

约束为：

$$d_B^\top u\le b_B$$

且 $M\succ0$，则：

$$d_B^\top u^\star\le b_B$$

因此在 fixed-batch first-order expansion 下：

$$D_B(\theta+u^\star)-D_B(\theta)=d_B^\top u^\star+O(\|u^\star\|^2)$$

所以：

$$D_B(\theta+u^\star)-D_B(\theta)\le b_B+O(\|u^\star\|^2)$$

### 16.2 不要过度 claim

不要写成：

> CASA guarantees the true KL never increases.

也不要写成：

> CASA gives an unbiased sequence-level KL gradient.

更安全的表述是：

> CASA controls the linearized increment of a fixed-batch empirical drift proxy.

这句虽然保守，但非常干净，审稿人很难攻击。

---

## 17. 最适合画成图的层级结构

可以在论文或组会里画成下面的堆栈：

```text
CASA-system / appendix
  ├── multi-version constraints
  ├── CASA-k / EMA drift
  └── active-set top-k versions

CASA-enhanced
  ├── sequence amplification Omega_B
  ├── log1p risk compression
  ├── global or verified local layer budget
  └── strict numerical branches

CASA-default
  ├── Huberized K3 drift
  ├── sqrt-Fisher-derived metric
  ├── risk-adaptive budget
  ├── post-optimizer projection
  └── CASA-layer

CASA-minimal
  ├── fixed-batch drift D_B
  ├── drift gradient d_B
  ├── amplification score m_B(u_0)=d_B^T u_0
  └── half-space projection

Conceptual core
  └── remove the update component that amplifies stale drift
```

这张图能直接回答“方案是不是太复杂”：

> 复杂的是上面的系统层和增强层；底层的 CASA-minimal 很简单。

---

## 18. 相关工作的定位审查

相关工作部分的逻辑可以保留，但建议写得更精确。

### 18.1 TRPO / PPO

定位：CASA 和 TRPO / PPO 都在控制 policy update，但控制对象不同。

- TRPO / PPO 控制新旧 policy 之间的一般 trust-region / clipped surrogate 行为。
- CASA 控制当前 update 对 stale batch behavior-current drift 的一阶增量。

推荐句子：

> CASA is trust-region-like in geometry, but its constraint is not a generic new-old policy KL; it is the update's first-order effect on behavior-current stale drift.

### 18.2 IMPALA / V-trace

定位：IMPALA / V-trace 处理 actor-learner lag 和 off-policy target correction；CASA 处理 actor update direction。

推荐句子：

> V-trace corrects off-policy targets, whereas CASA constrains the actor parameter displacement induced by stale data.

### 18.3 Asynchronous LLM RL systems

定位：Asynchronous RLHF、AReaL、A-3PO 等工作强调 generation-training 解耦、staleness 控制和 throughput；CASA 可以作为 actor-side stabilization module。

推荐句子：

> CASA is complementary to asynchronous RL systems: it does not replace rollout scheduling or off-policy correction, but adds an update-level stability constraint.

### 18.4 Rollout correction

定位：OpenRLHF / veRL 的 correction 方法主要在 sample/token/sequence 级别修正 importance ratio、mask 或 reward / advantage 估计；CASA 在 correction 之后约束 actual actor update。

推荐句子：

> Rollout correction changes how stale samples contribute to the loss; CASA changes whether the resulting optimizer step is allowed to amplify stale drift.

### 18.5 GAC

定位：GAC 是最接近的 baseline，因为它也做 projection / alignment control；区别在危险方向来源。

推荐句子：

> GAC controls time-gradient alignment; CASA controls distribution-drift alignment.

这句话可以保留，但需要在实验中把 GAC-style baseline 放进去，否则 related work 会显得没有实证回应。

### 18.6 KL gradient caveat

定位：CASA 必须明确 $D_B^\star$ 是 fixed-batch empirical drift objective，不宣称是 full sequence KL 的无偏梯度。

推荐句子：

> We do not differentiate a KL estimator as if it were an unbiased sequence-level KL objective; instead, we define and control a fixed-batch empirical drift proxy.

---

## 19. 最终建议

### 19.1 对论文写法

主文不要把完整方案一次性展开。建议：

- 第一遍只讲 CASA-minimal。
- 第二遍说 default implementation 加了 Huberized K3、Fisher-derived metric、risk-adaptive budget 和 layer-wise post-optimizer projection。
- 第三遍在 appendix 讲 $\Omega_B$、multi-version、CASA-k 和更多 ablation。

### 19.2 对实验写法

先证明三个最核心现象：

1. $m_B(u_0)=d_B^\top u_0$ 能预测 KL spike 或 validation dip。
2. CASA-minimal 能降低 `drift_pred_after`。
3. CASA-default 在 high-staleness 下比 scalar damping 和 rollout correction 更稳。

之后再证明增强组件：

- Fisher-derived metric 是否更好。
- adaptive budget 是否更好。
- $\Omega_B$ 是否更好。
- CASA-layer 是否足够接近 CASA-full。
- CASA-k 是否能降低成本。

### 19.3 对实现写法

先实现 P0/P1，不要一开始做 multi-version 和 CASA-k。最小可运行路线是：

```text
Huberized K3 drift
+ post-optimizer proposed delta
+ half-space projection
+ basic logs
```

然后再逐步加：

```text
sqrt-Fisher-derived metric
+ risk-adaptive budget
+ CASA-layer
+ Omega_B
+ verified layer allocation
+ CASA-k / multi-version
```

### 19.4 对命名

建议后续始终区分：

- **CASA principle**：update-level stale drift alignment control。
- **CASA-minimal**：fixed-batch drift + half-space projection。
- **CASA-default**：paper 主实验实现。
- **CASA-enhanced**：增强预算、sequence risk、layer allocation。
- **CASA-system**：multi-version、CASA-k、active-set extension。

这样 CASA 的 idea 会更锋利：

> CASA 不是一套很多旋钮的 recipe；CASA 是一个 update-level stale drift projection principle。其他组件只是让这个 principle 在大模型异步 RL 中更稳、更便宜、更容易验证。

---

## 20. 外部参考核对列表

以下外部参考用于校验 related work 的定位，不影响 CASA 的内部定义：

- TRPO: Trust Region Policy Optimization, Schulman et al., 2015. https://arxiv.org/abs/1502.05477
- PPO: Proximal Policy Optimization Algorithms, Schulman et al., 2017. https://arxiv.org/abs/1707.06347
- IMPALA / V-trace: Espeholt et al., 2018. https://arxiv.org/abs/1802.01561
- Asynchronous RLHF: Faster and More Efficient Off-Policy RL for Language Models, Noukhovitch et al., 2024. https://arxiv.org/abs/2410.18252
- AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning, Fu et al., 2025. https://arxiv.org/abs/2505.24298
- A-3PO: Accelerating Asynchronous LLM Training with Staleness-aware Proximal Policy Approximation, Li et al., 2025 / 2026 versions. https://arxiv.org/abs/2512.06547
- GAC: Stabilizing Asynchronous RL Training for LLMs via Gradient Alignment Control, Xu et al., 2026. https://arxiv.org/abs/2603.01501
- OpenRLHF off-policy correction documentation. https://openrlhf.readthedocs.io/en/latest/agent_training.html
- veRL rollout correction documentation. https://verl.readthedocs.io/en/latest/algo/rollout_corr.html
- KL gradient caveats: Tang and Munos, 2025. https://arxiv.org/abs/2506.09477

