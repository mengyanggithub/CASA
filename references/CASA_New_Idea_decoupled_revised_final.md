# CASA: Counterfactual Alignment for Stale-policy Adaptation

> 核心目标：把异步 / stale LLM RL 中的稳定性问题，从“样本要不要过滤”推进到“当前这一步 actor update 会不会继续放大 stale-policy drift”。CASA 将 stale batch 诱导出的 behavior-current drift 方向显式建模，并在 Fisher-derived 几何下对 actor 的实际参数位移做最小必要投影，只移除会继续扩大 stale drift 的有害更新分量。

---

## 0. 公式渲染与作用域说明

这版文档的公式按常见 Markdown / MathJax / KaTeX 渲染器优化：

- 所有 display math 都使用 `$$ ... $$`。
- 不使用 `aligned`、`split`、`cases`、`eqnarray` 等多行环境。
- 每个公式尽量写成单行。
- 不把复杂公式放进 Markdown 表格，避免 `|`、`_`、换行破坏解析。
- 涉及公式来源、梯度形式或闭式解的推导，统一放入 `<details>` 折叠块。

本文中的 $D_B^\star$ 是 **固定 stale batch 上的 empirical conditional drift proxy**。它把 batch 中的上下文 $h_t$ 和动作 token $a_t$ 视作已采样的固定数据，在这些固定上下文上刻画 behavior policy 与 current policy 的 token-level drift。它不是完整自回归 sequence distribution KL 的无偏梯度估计；因此本文所有一阶控制结论都应理解为 fixed-batch / fixed-context 上的 linearized update control。

---

## 1. 一句话 idea

**CASA: Counterfactual Alignment for Stale-policy Adaptation**。

在异步 RL 训练中，一个 batch 通常由较早的 behavior policy 生成，而 actor 更新发生在当前 policy 上。CASA 的核心假设是：stale batch 的风险不只取决于它“有多 stale”，更取决于当前 actor update 是否会把当前 policy 继续推离生成该 batch 的 behavior policy。

CASA 因此不直接做全局阻尼，也不直接按参数敏感度压缩全部梯度，而是显式构造 stale drift gradient：

$$d_B^\star = \nabla_\theta D_B^\star(\theta)$$

其中 $D_B^\star(\theta)$ 是一个 Huberized K3 / clipped-gradient KL proxy，用于度量当前 policy 与 behavior policy 在 stale batch $B$ 上的 token-level distributional drift。给定原始 actor 更新 $u_0$，CASA 判断：

$$d_B^{\star\top}u_0 > b_B$$

如果上式成立，说明按照一阶近似，这一步更新会超过允许预算并继续增大 stale drift。CASA 只在这种情况下介入，并把 $u_0$ 投影到一个安全半空间内。

最终目标可以压缩成一句话：

> CASA removes the update component that counterfactually increases behavior-current policy drift beyond a risk-adaptive budget.

---

## 2. 为什么这个 idea 有潜力

当前异步 LLM RL 的主要矛盾是：rollout 与 training 解耦可以显著提高吞吐，但 stale data 会引入 policy lag、importance ratio 尾部爆炸、KL spike、seed 方差增大和训练不稳定。已有很多方法在 sample/token/sequence 级别做 correction 或 filtering，但它们很少直接回答一个关键问题：

> 这一步 actor update 本身，是否正在沿着 stale drift 的方向继续推进？

CASA 的论文故事更像一个几何化的优化问题，而不是经验公式：

1. **问题定义清晰。** 异步 RL 的核心 failure mode 被定义为 stale drift amplification。
2. **方法动作精准。** 只投影超过预算的有害方向，不对所有高风险 batch 做 blanket damping。
3. **理论接口干净。** 方法是带闭式解的 Fisher-derived metric constrained projection。
4. **实验可诊断。** 可以直接记录 alignment、projection rate、drift increment、KL spike count、seed variance。
5. **工程可落地。** 可以从 full projection 降成本到 layer-wise projection 或 periodic projection。

如果实验显示 CASA 在 high-staleness 区域显著降低 KL spike 和 seed variance，并在强 rollout-correction baseline 之上稳定提升，那么它具备完整的 paper story。

---

## 3. 问题定义

设 rollout batch $B$ 由 behavior policy $\pi_b$ 生成，训练时当前 actor 为 $\pi_\theta$。对 response token $t$，定义 log-ratio：

$$r_t(\theta) = \log \pi_\theta(a_t \mid h_t) - \log \pi_b(a_t \mid h_t)$$

其中 $h_t$ 是 prompt 和之前生成 token 形成的上下文，$a_t$ 是当前 token。对应的 token importance ratio 是：

$$\rho_t(\theta) = \exp(r_t(\theta))$$

为了避免旧写法在 positive tail 上出现梯度符号错误，CASA 使用 Huberized K3 drift potential。对 $c>0$，先定义：

$$\psi_c(r) = \int_0^r \left[ \exp(\operatorname{clip}(u, -c, c)) - 1 \right] du$$

于是 token-level stale drift 定义为：

$$D_B^\star(\theta) = \frac{1}{N_B} \sum_{t \in B} \psi_c(r_t(\theta))$$

其中 $N_B$ 是有效 response token 数，$c$ 是 log-ratio 裁剪阈值。这个定义保留了 K3 形式 $e^r-r-1$ 在中心区域的 KL proxy 含义，同时在两侧 tail 上做线性化，保证一阶控制方向稳定。

它的梯度为：

$$d_B^\star = \nabla_\theta D_B^\star(\theta) = \frac{1}{N_B} \sum_{t \in B} \left[ \exp(\operatorname{clip}(r_t(\theta), -c, c)) - 1 \right] \nabla_\theta \log \pi_\theta(a_t \mid h_t)$$

这里默认 behavior log-prob 被 detach，且 batch 中的 $h_t,a_t$ 作为固定样本处理。这个梯度是 fixed-batch empirical drift objective 的梯度，而不是完整 sequence-level KL objective 的无偏策略梯度。

为了刻画 sequence-level importance-ratio 风险，设 $\mathcal S_B$ 是 batch 中的 response 序列集合，$|\mathcal S_B|$ 是 sequence 数，$|s|$ 是单条 response 的有效 token 数。定义每条 response 的平均 log-ratio：

$$\bar r_s(\theta) = \frac{1}{|s|} \sum_{t \in s} r_t(\theta)$$

对应的 length-normalized sequence ratio 是：

$$\tilde R_s(\theta) = \exp(\bar r_s(\theta))$$

再定义 sequence ratio amplification：

$$\Omega_B(\theta) = \max \left(1, \frac{1}{|\mathcal S_B|} \sum_{s \in \mathcal S_B} \exp(2\operatorname{clip}(\bar r_s(\theta), -c_s, c_s)) \right)$$

于是 batch-level stale risk 写成：

$$s_B(\theta) = D_B^\star(\theta)\Omega_B(\theta)$$

CASA 使用 $s_B$ 作为 detached risk intensity，用它决定 drift budget 的松紧；最终控制对象不是 $s_B$ 本身，而是当前 actor update 对 $D_B^\star$ 的一阶影响。

<details>
<summary>推导：为什么未裁剪的 K3 形式对应 behavior-to-current KL</summary>

固定上下文 $h$，令：

$$q(a) = \pi_b(a \mid h)$$

$$p(a) = \pi_\theta(a \mid h)$$

$$r(a) = \log p(a) - \log q(a)$$

$$\rho(a) = \frac{p(a)}{q(a)} = \exp(r(a))$$

假设 $p$ 对 $q$ 的支撑为正，或者 softmax policy 对所有 token 都给出正概率。因为样本来自 behavior policy $q$，所以：

$$\mathbb{E}_{a \sim q}[\rho(a)] = \sum_a q(a)\frac{p(a)}{q(a)} = 1$$

因此：

$$\mathbb{E}_{a \sim q}[\exp(r(a)) - r(a) - 1] = \mathbb{E}_{a \sim q}[\rho(a) - 1 - r(a)]$$

$$\mathbb{E}_{a \sim q}[\rho(a) - 1 - r(a)] = -\mathbb{E}_{a \sim q}\left[\log \frac{p(a)}{q(a)}\right]$$

$$-\mathbb{E}_{a \sim q}\left[\log \frac{p(a)}{q(a)}\right] = \mathbb{E}_{a \sim q}\left[\log \frac{q(a)}{p(a)}\right]$$

$$\mathbb{E}_{a \sim q}\left[\log \frac{q(a)}{p(a)}\right] = D_{\mathrm{KL}}(q\|p)$$

所以未裁剪的 $e^r-r-1$ 是 behavior-to-current KL 的单样本 proxy。若把 current-to-behavior KL 视为 forward KL，则这里也可称为 reverse-direction KL，但正文应始终明确方向为 $D_{\mathrm{KL}}(\pi_b\|\pi_\theta)$。

它还满足：

$$e^r-r-1 \ge 0$$

$$e^r-r-1 = \frac{1}{2}r^2 + O(r^3)$$

因此小 drift 区域近似二次惩罚，大 drift 区域保留 importance-ratio 形状。

</details>

<details>
<summary>推导：为什么不用旧的 clipped 写法</summary>

旧写法是：

$$D_B^{\mathrm{old}}(\theta) = \frac{1}{N_B} \sum_{t \in B} \left[ \exp(\operatorname{clip}(r_t(\theta), -c, c)) - r_t(\theta) - 1 \right]$$

这个写法只裁剪了指数项，没有裁剪线性项。当 $r_t>c$ 时：

$$\frac{\partial}{\partial r_t}\left[\exp(\operatorname{clip}(r_t, -c, c)) - r_t - 1\right] = -1$$

这意味着某个 token 的 positive log-ratio 已经过大时，继续增大 $r_t$ 反而会被该 proxy 认为是在降低风险，梯度方向不适合做一阶控制。

新的定义令：

$$\psi_c'(r) = \exp(\operatorname{clip}(r, -c, c)) - 1$$

当 $r>c$ 时：

$$\psi_c'(r) = e^c - 1 > 0$$

当 $r<-c$ 时：

$$\psi_c'(r) = e^{-c} - 1 < 0$$

因此正向 tail 和负向 tail 的一阶方向都保持正确。函数 $\psi_c$ 是 $C^1$ 的 piecewise-smooth potential，但在 $r=-c$ 和 $r=c$ 处二阶导数不连续；这不影响一阶半空间投影。

</details>

<details>
<summary>展开：Huberized K3 potential 的分段形式</summary>

中心区域保持 K3 形式：

$$\psi_c(r) = e^r - r - 1 \quad \text{for } -c \le r \le c$$

左侧 tail 线性外推：

$$\psi_c(r) = e^{-c} + c - 1 + (e^{-c} - 1)(r + c) \quad \text{for } r < -c$$

右侧 tail 线性外推：

$$\psi_c(r) = e^c - c - 1 + (e^c - 1)(r - c) \quad \text{for } r > c$$

这个函数在 $r=0$ 处取最小值：

$$\psi_c(0) = 0$$

并且整体非负：

$$\psi_c(r) \ge 0$$

</details>

<details>
<summary>推导：为什么 \Omega_B 是 length-normalized sequence amplification</summary>

一条 response 的完整 sequence likelihood ratio 是：

$$R_s(\theta) = \prod_{t \in s} \frac{\pi_\theta(a_t \mid h_t)}{\pi_b(a_t \mid h_t)}$$

因为：

$$\log R_s(\theta) = \sum_{t \in s} r_t(\theta)$$

所以：

$$R_s(\theta) = \exp\left(\sum_{t \in s} r_t(\theta)\right)$$

CASA 使用平均 log-ratio：

$$\bar r_s(\theta) = \frac{1}{|s|}\sum_{t \in s}r_t(\theta)$$

因此：

$$\exp(\bar r_s(\theta)) = R_s(\theta)^{1/|s|}$$

所以 $\Omega_B$ 中的 $\exp(2\bar r_s)$ 不是 full sequence ratio 的二阶矩，而是 length-normalized sequence ratio 的二阶矩 proxy。这个设计避免长 response 的完整乘积 ratio 过度支配 batch risk。

</details>

---

## 4. 核心几何观点：stale drift amplification

定义 stale drift gradient：

$$d_B^\star = \nabla_\theta D_B^\star(\theta)$$

对一个参数更新 $u$，一阶近似给出：

$$D_B^\star(\theta+u) = D_B^\star(\theta) + d_B^{\star\top}u + O(\|u\|^2)$$

如果：

$$d_B^{\star\top}u > 0$$

那么这一步更新会在 fixed-batch linearization 下继续增大当前 policy 与 behavior policy 在 stale batch 上的 token-level distributional drift。CASA 将这种现象称为 **stale drift amplification**。

因此 CASA 的安全约束是：

$$d_B^{\star\top}u \le b_B$$

其中 $b_B$ 是由 stale risk 自适应决定的 drift budget。risk 越高，$b_B$ 越小；risk 较低时，允许少量正 alignment，以免过度保守。

这个观点的关键是：stale 风险不是只看 batch 静态状态，而是看当前 update 的 counterfactual first-order effect。

<details>
<summary>推导：d_B^{\star\top}u 的 token-level 含义</summary>

令：

$$g_t = \nabla_\theta \log \pi_\theta(a_t \mid h_t)$$

$$w_t = \exp(\operatorname{clip}(r_t(\theta), -c, c)) - 1$$

则：

$$d_B^\star = \frac{1}{N_B} \sum_{t \in B} w_tg_t$$

因此：

$$d_B^{\star\top}u = \frac{1}{N_B}\sum_{t \in B} w_tg_t^\top u$$

一阶近似下：

$$g_t^\top u \approx \log \pi_{\theta+u}(a_t \mid h_t) - \log \pi_\theta(a_t \mid h_t)$$

所以：

$$d_B^{\star\top}u \approx \frac{1}{N_B}\sum_{t \in B} w_t\left[\log \pi_{\theta+u}(a_t \mid h_t) - \log \pi_\theta(a_t \mid h_t)\right]$$

当 $r_t>0$ 时，当前 actor 已经比 behavior policy 更偏向该 stale token，此时 $w_t>0$。如果 update 继续提高该 token 的 log-prob，则该 token 对 $d_B^{\star\top}u$ 的贡献为正。

当 $r_t<0$ 时，当前 actor 已经比 behavior policy 更不偏向该 stale token，此时 $w_t<0$。如果 update 继续降低该 token 的 log-prob，则该 token 对 $d_B^{\star\top}u$ 的贡献同样为正。

因此 $d_B^{\star\top}u>0$ 的含义是：当前 update 正在把 observed stale token 上已经偏离 behavior policy 的方向继续推远。

</details>

---

## 5. Fisher-derived metric：用策略敏感度定义投影几何

CASA 需要一个正定对角 metric $M$ 来定义“离原始 update 最近”。严格的 policy Fisher diagonal 通常来自 score gradient second moment：

$$F_i^{\mathrm{score}} \leftarrow \beta F_i^{\mathrm{score}} + (1-\beta)\frac{1}{N_B}\sum_{t \in B}\left(\nabla_{\theta_i}\log\pi_\theta(a_t\mid h_t)\right)^2$$

如果实现中为了便宜而使用 actor loss gradient 的平方：

$$\widehat F_i \leftarrow \beta \widehat F_i + (1-\beta)g_{\mathrm{actor},i}^2$$

那么 $\widehat F_i$ 应称为 **Fisher-like optimizer sensitivity second moment**，而不是严格 Fisher diagonal。因为 PPO / GRPO actor gradient 通常带有 advantage、clip mask、loss weighting 等因素，不等价于 score-gradient Fisher。

主文建议统一称 CASA 使用 **sqrt-Fisher-derived diagonal metric**：

$$M_i = \frac{\sqrt{F_i+\epsilon}}{\frac{1}{P}\sum_{j=1}^P\sqrt{F_j+\epsilon}+\epsilon}$$

其中 $P$ 是被跟踪参数总数。对应的 metric norm 是：

$$\|u\|_M^2 = \sum_i M_iu_i^2$$

直觉是：在对策略分布更敏感的参数方向上，投影代价更大，更新更保守；在不敏感方向上，允许更自由的调整。

如果想写更理论化的版本，可以把 $M_i\propto F_i$ 称为 diagonal Fisher metric，把 $M_i\propto\sqrt{F_i}$ 称为 numerically robust Fisher-derived metric。本文默认采用后者，因为它对 heavy-tailed second moment 更稳定。

---

## 6. CASA 的约束投影

设 $u_0$ 是原始 actor 更新方向。更准确地说，$u_0$ 是 optimizer 准备施加到参数上的实际位移，而不是裸梯度。对 SGD，$u_0=-\eta g$；对 Adam / AdamW / Adafactor，推荐先计算 proposed parameter delta，再对 delta 做投影。

CASA 求解下面的投影问题：

$$u^\star = \arg\min_u \frac{1}{2}\|u-u_0\|_M^2$$

约束为：

$$d_B^{\star\top}u \le b_B$$

这个问题在 $M\succ0$ 时有闭式解。先定义：

$$H_B = d_B^{\star\top}M^{-1}d_B^\star$$

若 $d_B^{\star\top}u_0\le b_B$，则：

$$u^\star = u_0$$

若 $d_B^{\star\top}u_0>b_B$ 且 $H_B>\epsilon_H$，则：

$$\alpha = \frac{d_B^{\star\top}u_0-b_B}{H_B}$$

$$u^\star = u_0 - \alpha M^{-1}d_B^\star$$

若 $H_B\le\epsilon_H$，说明可投影方向几乎为零，实践中设 $\alpha=0$ 或仅触发日志告警。这样写可以保证在 exact arithmetic 和 $H_B>0$ 时严格满足半空间约束。

注意不要把闭式解写成：

$$\alpha = \frac{\max(0,d_B^{\star\top}u_0-b_B)}{H_B+\epsilon}$$

这个数值近似虽然稳定，但在约束激活时一般只能得到近似可行解，不能作为严格投影定理的公式。若实现确实需要防止除零，应使用上面的 threshold branch。

因此 CASA 的关键性质是：

> Safe updates pass through unchanged; unsafe updates lose only their stale-amplifying component needed to satisfy the budget.

<details>
<summary>推导：Fisher-derived metric 半空间投影的闭式解</summary>

目标函数是：

$$\min_u \frac{1}{2}(u-u_0)^\top M(u-u_0)$$

约束是：

$$d_B^{\star\top}u \le b_B$$

构造拉格朗日函数：

$$\mathcal L(u,\alpha) = \frac{1}{2}(u-u_0)^\top M(u-u_0) + \alpha(d_B^{\star\top}u-b_B)$$

其中：

$$\alpha \ge 0$$

一阶条件为：

$$M(u-u_0)+\alpha d_B^\star = 0$$

因此：

$$u = u_0 - \alpha M^{-1}d_B^\star$$

如果原始更新已经安全，即：

$$d_B^{\star\top}u_0\le b_B$$

则互补松弛给出：

$$\alpha=0$$

如果约束激活，则：

$$d_B^{\star\top}u=b_B$$

代入闭式形式：

$$d_B^{\star\top}u_0 - \alpha d_B^{\star\top}M^{-1}d_B^\star = b_B$$

所以：

$$\alpha = \frac{d_B^{\star\top}u_0-b_B}{d_B^{\star\top}M^{-1}d_B^\star}$$

</details>

---

## 7. 风险自适应 alignment budget

先定义 Fisher-normalized staleness alignment：

$$A_B(u_0) = \frac{d_B^{\star\top}u_0}{\sqrt{u_0^\top Mu_0}\sqrt{d_B^{\star\top}M^{-1}d_B^\star}+\epsilon}$$

忽略 $\epsilon$ 时，$A_B(u_0)$ 是 $M$-inner-product 下 $u_0$ 与 $M^{-1}d_B^\star$ 的 cosine，因此由 Cauchy-Schwarz 可知：

$$-1 \le A_B(u_0) \le 1$$

再定义 compressed stale risk：

$$q_B = \log(1+\max(0,\operatorname{sg}[s_B(\theta)]))$$

其中 $\operatorname{sg}[\cdot]$ 表示 risk scalar 在 budget controller 中 detached，不把 $s_B$ 当作需要反向传播的 loss。

给出 alignment cap：

$$a_B = \frac{a_0}{1+\lambda_q q_B}$$

最终 drift budget 写成：

$$b_B = a_B\sqrt{u_0^\top Mu_0}\sqrt{d_B^{\star\top}M^{-1}d_B^\star}$$

这个 $b_B$ 是 **基于原始 proposed update $u_0$ 的 absolute drift budget**。它控制的是：

$$d_B^{\star\top}u^\star\le b_B$$

它不等价于严格保证最终 normalized alignment $A_B(u^\star)\le a_B$，因为 $A_B(u^\star)$ 的分母依赖 $u^\star$。当前写法的优点是约束保持线性，投影有闭式解。

直觉是：当 stale risk 小时，允许原始更新和 stale drift 有一定正 alignment；当 stale risk 爆发时，alignment cap 收紧，CASA 更积极地移除危险分量。

默认建议使用：

$$s_B(\theta) = D_B^\star(\theta)\Omega_B(\theta)$$

$$q_B = \log(1+\max(0,\operatorname{sg}[D_B^\star(\theta)\Omega_B(\theta)]))$$

这个形式对 heavy-tailed risk 更稳，避免 raw risk 尖峰直接导致过强投影。

---

## 8. Multi-version extension：多个 behavior policy 的安全约束

异步系统里，一个训练 batch 可能混合来自多个 rollout version 的样本。设 behavior version 集合为 $\mathcal V$，每个 version 对应一个 behavior policy $\pi_b^{(v)}$。对 version $v$ 中的 token 定义：

$$r_t^{(v)}(\theta) = \log \pi_\theta(a_t \mid h_t) - \log \pi_b^{(v)}(a_t \mid h_t)$$

对应 drift：

$$D_v^\star(\theta) = \frac{1}{N_v}\sum_{t \in B_v}\psi_c(r_t^{(v)}(\theta))$$

对应 drift gradient：

$$d_v^\star = \nabla_\theta D_v^\star(\theta)$$

也可以显式写成：

$$d_v^\star = \frac{1}{N_v}\sum_{t \in B_v}\left[\exp(\operatorname{clip}(r_t^{(v)}(\theta), -c, c))-1\right]\nabla_\theta\log\pi_\theta(a_t\mid h_t)$$

CASA 可以扩展为多约束投影：

$$u^\star = \arg\min_u \frac{1}{2}\|u-u_0\|_M^2$$

约束为：

$$d_v^{\star\top}u \le b_v \quad \text{for all } v\in\mathcal V$$

这个多约束版本通常不能用单个 $\alpha$ 解决。若 active set 为 $\mathcal A$，令 $D_\mathcal A$ 是以 $d_v^\star$ 为列向量组成的矩阵，$b_\mathcal A$ 是对应 budget 向量，则 KKT 形式为：

$$u^\star = u_0 - M^{-1}D_\mathcal A\alpha$$

其中 $\alpha\ge0$ 满足小规模线性系统：

$$D_\mathcal A^\top M^{-1}D_\mathcal A\alpha = D_\mathcal A^\top u_0 - b_\mathcal A$$

并配合 active-set 选择和非负性检查。实际实现中不需要解大规模通用 QP。可以只保留 top-k high-risk versions，或者按 layer 聚合后解小规模 active-set 问题。

这个扩展能把 CASA 从单 batch correction 推到真正的 multi-version asynchronous RL setting。

---

## 9. 算法流程

### 9.1 CASA-full

对每个 actor update step：

1. 用 stale batch $B$ 正常计算 PPO / GRPO actor loss。
2. 在参数仍为当前 $\theta$ 时，用 current policy log-prob 和 behavior log-prob 计算 $D_B^\star(\theta)$、$\Omega_B(\theta)$、$s_B(\theta)$。
3. 对 $D_B^\star(\theta)$ 求梯度，或直接按显式公式加权 score gradient，得到 $d_B^\star$。
4. 用 score gradient second moment 或 actor-gradient second moment 更新 $F_i$，得到 sqrt-Fisher-derived metric $M$。
5. 得到 optimizer proposed update $u_0$。对 Adam / AdamW / Adafactor，推荐通过临时 step 或 functional optimizer 取出实际 parameter delta。
6. 计算 $q_B$、$a_B$、$b_B$、$H_B$ 和 $\alpha$。
7. 用 $u^\star=u_0-\alpha M^{-1}d_B^\star$ 替换原始 update。
8. 应用 $u^\star$，完成 optimizer step。

注意：$d_B^\star$ 应该在 update 前的 $\theta$ 上计算，因为约束控制的是 $D_B^\star(\theta+u)$ 在当前点的一阶增量。

### 9.2 CASA-layer

为了降低成本，可以按 layer 或 parameter group 投影。对第 $l$ 层：

$$u_l^\star = u_l - \alpha_lM_l^{-1}d_l^\star$$

定义：

$$H_l = d_l^{\star\top}M_l^{-1}d_l^\star$$

若 $d_l^{\star\top}u_l>b_l$ 且 $H_l>\epsilon_H$，则：

$$\alpha_l = \frac{d_l^{\star\top}u_l-b_l}{H_l}$$

否则 $\alpha_l=0$。

CASA-layer 只需要记录每层的 $d_l^{\star\top}u_l$、$d_l^{\star\top}M_l^{-1}d_l^\star$ 和 $u_l^\top M_lu_l$，内存和通信压力更低。

如果希望 layer-wise 约束推出全局约束，可以分配 layer budget 使得：

$$\sum_l b_l \le b_B$$

并让每层都满足：

$$d_l^{\star\top}u_l^\star\le b_l$$

此时可推出：

$$d_B^{\star\top}u^\star = \sum_l d_l^{\star\top}u_l^\star \le \sum_l b_l \le b_B$$

一种简单分配是：

$$b_l = \omega_l b_B$$

其中：

$$\omega_l = \frac{\sqrt{u_l^\top M_lu_l}\sqrt{d_l^{\star\top}M_l^{-1}d_l^\star}}{\sum_k \sqrt{u_k^\top M_ku_k}\sqrt{d_k^{\star\top}M_k^{-1}d_k^\star}+\epsilon}$$

如果每层直接使用自己的 local budget：

$$b_l = a_B\sqrt{u_l^\top M_lu_l}\sqrt{d_l^{\star\top}M_l^{-1}d_l^\star}$$

那么 CASA-layer 是局部近似控制，不应声称等价于 full global projection。

### 9.3 CASA-k

CASA-k 每 $k$ 个 update 计算一次 $d_B^\star$，其余 step 复用 drift gradient EMA：

$$\bar d \leftarrow \gamma\bar d + (1-\gamma)d_B^\star$$

投影时使用 $\bar d$ 替代当前 batch 的 $d_B^\star$。这个版本适合大模型长跑。

需要明确：CASA-k 会牺牲 exact per-step fixed-batch drift control，换取更低成本。理论命题 11.1 只对使用当前 $d_B^\star$ 的 exact projection 直接成立；使用 $\bar d$ 时应称为 amortized / approximate control。

---

## 10. 推荐实现方式

为了避免 Adam 符号和预条件带来的歧义，推荐先做 **post-optimizer projection**：

1. optimizer step 前保存参数 $\theta$。
2. 在 $\theta$ 上计算 actor loss、当前 log-prob、$D_B^\star(\theta)$、$d_B^\star$ 和 metric $M$。
3. 正常 optimizer step 得到临时参数 $\theta_{\mathrm{tmp}}$。
4. 定义 proposed update：

$$u_0 = \theta_{\mathrm{tmp}} - \theta$$

5. 将参数 tensor 恢复到 $\theta$。
6. 计算 CASA projection 得到 $u^\star$。
7. 设置最终参数：

$$\theta \leftarrow \theta + u^\star$$

这种实现直接作用于实际参数位移，因此适用于 Adam、AdamW、Adafactor 等优化器。

工程细节：临时 optimizer step 会更新 Adam moments、二阶矩和 step count。推荐保留这些 optimizer states，只恢复 parameter tensor，再应用 projected delta。这样 $u_0$ 对应的 moment update 与最终 step 仍来自同一次 actor gradient。若要完全避免状态副作用，可以使用 functional optimizer 显式计算 $u_0$ 和新 optimizer state。

实现时建议把 $d_B^\star$ 的 backward 与 optimizer moment update 分开：drift backward 只用于得到 projection vector，不应被 Adam 当作 actor loss gradient 累进到一阶、二阶矩里。

如果想做更便宜的版本，可以使用 gradient-space approximation。对 SGD 近似，若 $u_0=-\eta g$，则：

$$g^\star = g + \frac{\alpha}{\eta}M^{-1}d_B^\star$$

因为：

$$u^\star = -\eta g - \alpha M^{-1}d_B^\star = -\eta\left(g+\frac{\alpha}{\eta}M^{-1}d_B^\star\right)$$

但主实验建议优先使用 post-optimizer projection，理论和实现都更清楚。

---

## 11. 理论命题

### 11.1 Linearized stale drift control

如果 $u^\star$ 由 exact CASA projection 得到，且 $H_B>0$，则满足：

$$d_B^{\star\top}u^\star \le b_B$$

因此一阶展开下：

$$D_B^\star(\theta+u^\star)-D_B^\star(\theta) = d_B^{\star\top}u^\star + O(\|u^\star\|^2)$$

于是：

$$D_B^\star(\theta+u^\star)-D_B^\star(\theta) \le b_B + O(\|u^\star\|^2)$$

这说明 CASA 对 stale batch 的 **linearized drift increment** 给出了显式上界。不能把该命题写成真实非线性 drift increment 必然严格小于 $b_B$，除非额外引入 smoothness 和 step-size 控制。

### 11.2 Fisher-derived metric 最小扰动

在所有满足 drift budget 的更新中，CASA 选择离原始 update 最近的那个：

$$u^\star = \arg\min_{u:d_B^{\star\top}u\le b_B}\frac{1}{2}\|u-u_0\|_M^2$$

这说明 CASA 不是盲目缩小更新，而是在 Fisher-derived 几何下做最小必要修正。

### 11.3 Smoothness bound

如果 $D_B^\star$ 在 $M$ 范数下是 $L_B$-smooth，则：

$$D_B^\star(\theta+u^\star) \le D_B^\star(\theta)+d_B^{\star\top}u^\star+\frac{L_B}{2}\|u^\star\|_M^2$$

结合投影约束：

$$D_B^\star(\theta+u^\star) \le D_B^\star(\theta)+b_B+\frac{L_B}{2}\|u^\star\|_M^2$$

如果再配合 PPO clip、update norm clipping 或 trust-region style step-size control，就能得到 stale drift 的二阶控制解释。

### 11.4 为什么不是简单 KL penalty

以下公式使用 minimization loss 约定。如果 actor objective 写成 reward maximization 的 ascent direction，符号需要相应反转。

KL penalty 会把目标改成：

$$L_{\mathrm{penalty}} = L_{\mathrm{RL}} + \lambda D_B^\star$$

对应梯度为：

$$g_{\mathrm{penalty}} = g_{\mathrm{RL}} + \lambda d_B^\star$$

这种做法无论原始更新是否安全，都会持续惩罚 $D_B^\star$。CASA 只在约束被违反时介入，因此更像 active-set trust region，而不是固定 KL regularization。

同时，CASA 明确区分两个对象：

$$s_B = D_B^\star\Omega_B$$

用于决定风险强度和 budget；

$$d_B^{\star\top}u$$

用于判断当前 update 是否正在放大 stale drift。

---

## 12. 和类似工作的关系

### 12.1 TRPO / PPO

TRPO 用 KL trust region 约束 policy update，PPO 用 clipped surrogate 近似 trust-region 行为。CASA 的共同点是控制 policy update；区别是 CASA 约束的不是新旧参数之间的一般 KL，而是当前 update 对 stale batch behavior-current drift 的一阶增量。

### 12.2 IMPALA / V-trace

IMPALA 通过 actor-learner 解耦提高吞吐，并用 V-trace 修正 off-policy target。CASA 的问题域同样是 policy lag，但 CASA 不修改 value target，而是直接约束 actor parameter update 的分布漂移方向。

### 12.3 异步 LLM RL 系统

Asynchronous RLHF、AReaL、decoupled PPO、A-3PO 等异步训练路线关注 generation 与 training 的解耦，以及 stale data 下的 PPO / GRPO 近似。CASA 可以作为 actor-side stabilization module，与这些系统组合使用。

### 12.4 Rollout correction

OpenRLHF 和 veRL 等系统提供 token-level、sequence-level 或 sample-level correction，例如 TIS、ICEPOP、Seq-Mask-TIS、Token-TIS、Seq-TIS、Seq-MIS、Geo-RS 等。CASA 的定位不同：它不替代 sample correction，而是在 correction 之后继续约束 actor update 本身。

### 12.5 GAC: Gradient Alignment Control

GAC 关注异步 RL 中连续梯度方向过度一致导致的 overshooting，并通过 gradient alignment control 缓解。CASA 与其接近，但危险方向的定义不同：GAC 的危险方向来自梯度历史，CASA 的危险方向来自 stale batch 的 behavior-current distribution drift。

一句话区别：

> GAC controls time-gradient alignment; CASA controls distribution-drift alignment.

### 12.6 Natural gradient / K-FAC / Fisher geometry

Natural gradient 和 K-FAC 使用 Fisher 几何来改善优化。CASA 也使用 Fisher-derived metric，但目的不是单纯做预条件，而是在策略敏感空间里定义“离原始 update 最近的安全投影”。

### 12.7 EWC / continual learning

EWC 使用 Fisher 估计参数重要性，防止遗忘。CASA 不把 Fisher 当作静态参数保护强度，而是把 Fisher-derived metric 作为投影几何，使 stale drift correction 在策略敏感方向上更保守。

### 12.8 PCGrad / GEM / gradient surgery

PCGrad、GEM、A-GEM 等方法通过投影处理多任务或持续学习中的冲突梯度。CASA 借鉴了“投影掉有害分量”的优化思想，但约束不是任务冲突，而是 stale rollout policy 与 current policy 之间的分布漂移。

### 12.9 KL gradient caveat

直接把 KL estimate 当作普通 loss 进行 autodiff 在 RL sequence setting 中可能遗漏采样分布项或产生有偏实现。CASA 的 $D_B^\star$ 明确限定为 fixed stale batch 上的 empirical drift objective，因此 $d_B^\star=\nabla_\theta D_B^\star$ 是这个固定样本目标的梯度，而不宣称是完整自回归 KL objective 的无偏策略梯度。

---

## 13. 实验设计：达到 ICLR 水准需要什么

### 13.1 主实验设置

第一阶段建议沿用已有 stale RL 设置，保证可比性：

- Model: Qwen2.5-Math-7B。
- Train: GSM8K。
- Eval: MATH-500。
- RL algorithm: GRPO 或 PPO-style actor update。
- Staleness: $\tau=64$。
- Seeds: 至少 5 个。

主要对比：

1. synchronous 或 low-staleness upper bound。
2. stale baseline。
3. scalar KL penalty。
4. scalar gradient damping。
5. parameter-wise damping baseline。
6. sample-level rollout correction，例如 TIS、Seq-TIS、Geo-RS、K3-RS 或 Token-TIS。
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

$$\tau \in \{0,16,32,64,128\}$$

理想结果不是 $\tau=64$ 单点赢，而是 CASA 在 high-staleness 下退化更慢。

### 13.3 机制图

CASA 论文需要以下机制图：

1. `staleness_alignment`: $A_B(u_0)$ 的时间序列。
2. `alignment_cap`: $a_B$ 的时间序列。
3. `projection_rate`: $\Pr(\alpha>0)$。
4. `projection_strength`: $\|u_0-u^\star\|_M/\|u_0\|_M$。
5. `drift_pred_before`: $d_B^{\star\top}u_0$。
6. `drift_pred_after`: $d_B^{\star\top}u^\star$。
7. `huber_k3_drift`: $D_B^\star(\theta)$。
8. `omega`: $\Omega_B(\theta)$。
9. `risk_log1p`: $q_B$。
10. `KL spike count`: actor KL 或 Huberized K3 drift 超阈次数。
11. `validation dip after spike`: 风险峰值后若干 step 内 validation drop 的统计。

### 13.4 消融实验

| Variant | 目的 |
|---|---|
| CASA without Fisher-derived metric | 验证投影几何是否必要 |
| CASA with Euclidean projection | 验证 metric choice 的影响 |
| CASA with constant budget | 验证 risk-adaptive budget 是否必要 |
| CASA with raw risk | 验证 `log1p` risk compression 是否必要 |
| CASA with token drift only | 验证 sequence-level amplification 是否必要 |
| CASA with old clipped drift | 验证旧的 `exp(clip(r))-r-1` 是否存在梯度方向问题 |
| CASA-layer global budget allocation | 验证 layer-wise 是否能近似 full global projection |
| CASA-layer local budget | 验证最便宜版本的 practical value |
| CASA-k with different k | 验证 drift gradient 计算频率 |
| CASA post-optimizer vs gradient-space | 验证实现方式对 Adam 的影响 |
| strict denominator vs denominator-plus-epsilon | 验证严格投影与近似投影的差别 |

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
2. We propose CASA, a counterfactual alignment method that projects actor updates away from directions that increase behavior-current policy drift beyond a risk-adaptive budget.
3. We derive a closed-form Fisher-derived metric projection with a risk-adaptive alignment budget.
4. We introduce a Huberized K3 drift potential whose gradient remains well-behaved under log-ratio clipping.
5. We clarify that CASA controls a fixed-batch linearized drift proxy rather than claiming an unbiased full sequence-KL gradient.
6. We introduce diagnostics for staleness alignment, projection rate, and predicted drift increment.
7. We show CASA reduces KL spikes, lowers seed variance, and improves high-staleness RL performance compared with scalar damping, rollout correction, and gradient-alignment baselines.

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

### 15.2 默认超参

初始推荐：

```yaml
use_casa: true
casa_mode: layer
casa_drift: huberized_k3
casa_use_omega: true
casa_risk_transform: log1p
casa_fisher_ema_decay: 0.95
casa_metric: sqrt_fisher_derived
casa_metric_source: score_grad_second_moment
casa_projection_freq: 1
casa_drift_grad_freq: 1
casa_drift_clip: 5.0
casa_seq_clip: 2.0
casa_alignment_cap_base: 0.10
casa_alignment_cap_lambda: 0.20
casa_multi_version_topk: 1
casa_denominator_eps: 1e-12
casa_metric_eps: 1e-8
casa_layer_budget: global_allocated
```

### 15.3 最小可运行版本

最快 MVP：

1. 先实现 CASA-layer。
2. 使用 Huberized K3 drift 作为 $D_B^\star(\theta)$。
3. 使用 log1p risk 计算 alignment cap。
4. 使用 post-optimizer projection，避免 Adam 符号问题。
5. 先用 local layer budget 跑通，再增加 global allocated layer budget。
6. 只在 $\tau=64$ 下跑 stale baseline、sample correction baseline、CASA-layer 三组，每组 3 seeds。
7. 如果 3 seeds 中 KL spike 和 seed variance 明显下降，再扩大到 5 seeds 和 tau sweep。

---

## 16. 风险与应对

### 风险 1：额外 backward 成本太高

应对：主推 CASA-layer 或 CASA-k。CASA-full 用作 oracle 和机制验证，CASA-layer 作为 practical method。

### 风险 2：projection 过强导致学习变慢

应对：使用 alignment cap，而不是硬要求 $d_B^{\star\top}u\le0$。允许小的正 drift，只在 high-risk 时收紧。

### 风险 3：$d_B^\star$ 噪声太大

应对：对 drift gradient 做 EMA，或者只做 layer-wise aggregation。也可以只在 $q_B$ 超过分位数阈值时计算 $d_B^\star$。

### 风险 4：sample-level correction 已经足够

应对：把 CASA 定位成 complementary update-level control。实验中测试 `rollout correction + CASA`，证明 sample-level correction 后仍有 update-level drift 可控。

### 风险 5：只在单个任务上有效

应对：必须做 staleness scaling 和至少一个额外 domain。否则容易被认为只是对单个 setting 的调参。

### 风险 6：旧 drift 定义和新 drift 定义实验差异不明显

应对：重点比较 positive tail clipping 区域的 gradient sign、projection trigger、drift_pred_after 和 KL spike。即使最终 accuracy 差异不大，新定义也更适合作为安全约束的一阶控制对象。

### 风险 7：审稿人质疑 Fisher 命名

应对：正文统一使用 Fisher-derived metric。只有当 $F_i$ 由 score gradient second moment 估计时，才称为 diagonal Fisher estimate。若用 actor loss gradient EMA，则明确称为 Fisher-like optimizer sensitivity metric。

### 风险 8：审稿人质疑理论 guarantee 过强

应对：11.1 只写 linearized guarantee；真实非线性 drift 使用 11.3 的 smoothness bound，并明确需要 step-size / update norm control。

---

## 17. 最终路线图

建议把 CASA 作为一个全新的主线 idea：

> Counterfactual alignment for stale-policy updates in asynchronous LLM RL.

短期目标是证明三个现象：

1. stale drift alignment 可以预测 KL spike 或 validation dip。
2. CASA projection 可以显著降低 drift_pred_after、projection 后 KL spike 和 seed 方差。
3. CASA 在 high-staleness tau sweep 中比 scalar damping、sample correction 和 gradient-alignment baseline 退化更慢。

如果这三点成立，论文主张会非常清楚：

> 异步 LLM RL 的关键稳定性瓶颈不是简单的 stale sample presence，而是 actor update 对 stale drift 的 counterfactual amplification；CASA 用 Fisher-derived metric projection 精准移除超过风险预算的有害分量。

---

## 18. 参考工作列表

### Classic policy optimization

- Trust Region Policy Optimization, Schulman et al., 2015. https://arxiv.org/abs/1502.05477
- Proximal Policy Optimization Algorithms, Schulman et al., 2017. https://arxiv.org/abs/1707.06347
- Approximating KL Divergence, Schulman, 2020. https://joschu.net/blog/kl-approx.html

### Distributed / asynchronous RL

- IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures, Espeholt et al., 2018. https://arxiv.org/abs/1802.01561
- Asynchronous RLHF: Faster and More Efficient Off-Policy RL for Language Models, Noukhovitch et al., 2024. https://arxiv.org/abs/2410.18252
- AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning, Fu et al., 2025. https://arxiv.org/abs/2505.24298
- A-3PO: Accelerating Asynchronous LLM Training with Staleness-aware Proximal Policy Approximation, Li et al., 2025. https://arxiv.org/abs/2512.06547

### Rollout correction in LLM RL systems

- OpenRLHF RL Training Guide: off-policy correction with TIS / ICEPOP / Seq-Mask-TIS. https://openrlhf.readthedocs.io/en/latest/agent_training.html
- veRL Rollout Correction documentation. https://verl.readthedocs.io/en/latest/algo/rollout_corr.html
- veRL Mathematical Formulations of Rollout Correction Methods. https://verl.readthedocs.io/en/latest/algo/rollout_corr_math.html

### KL gradient and estimator caveats

- On a few pitfalls in KL divergence gradient estimation for RL, Tang and Munos, 2025. https://arxiv.org/pdf/2506.09477

### Gradient projection / geometry

- A Natural Policy Gradient, Kakade, 2001. https://papers.neurips.cc/paper/2073-a-natural-policy-gradient
- Optimizing Neural Networks with Kronecker-factored Approximate Curvature, Martens and Grosse, 2015. https://arxiv.org/abs/1503.05671
- Gradient Surgery for Multi-Task Learning, Yu et al., 2020. https://arxiv.org/abs/2001.06782
