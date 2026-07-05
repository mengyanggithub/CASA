# CASA-V2: Boundary Alignment for Stale-policy Adaptation

> **版本**：2026-06-27  
> **定位**：CASA-V2 是一个最小化的 post-optimizer update guard，只阻止 optimizer update 继续扩大已经越界的 sequence-level importance-sampling boundary violation。  
> **核心原则**：不再控制普通 behavior-current drift；只控制已经越过 IS 安全边界的 sequence ratio violation 的一阶继续增长。

---

## 0. Executive Summary

CASA-V1 的核心失败不是投影公式错误，而是投影目标过宽。V1 把 fixed-batch behavior-current drift 的一阶增加：

$$
d_B^{\star\top}u_0>0
$$

直接解释为 harmful stale drift amplification。但实验显示，在 tau=16 的健康 GRPO 训练中，这个量几乎每步为正，很可能主要反映正常学习：current policy 通过 RL 自然离开旧 behavior policy。于是 always-on / low-budget projection 会系统性删除 task-useful update 分量。

CASA-V2 因此把干预对象从：

$$
\text{increase ordinary behavior-current drift}
$$

收窄为：

$$
\text{increase already-out-of-bound sequence IS violation}
$$

CASA-V2 不问：

$$
\text{这一步是否让 current policy 离 behavior policy 更远？}
$$

因为这可能就是学习。

CASA-V2 只问：

$$
\boxed{\text{这一步是否让已经越界的 sequence IS ratio 更越界？}}
$$

如果不是，完全不动。如果是，用最小欧氏半空间投影移除这一阶 violation-growth 分量。

---

## 1. 背景与失败经验

### 1.1 CASA-V1 的负结果

CASA-V1 实验中真正被测试的是 **CASA-minimal projection**：

- fixed-batch drift；
- post-optimizer proposed update $u_0$；
- Euclidean half-space projection；
- fixed / zero budget。

CASA-default 中的 Fisher-derived metric、risk-adaptive budget、CASA-layer 没有实现，也没有运行。因此，CASA-V1 的失败不能外推为 Fisher/default 全失败；但它足以说明 raw drift projection 这条路线存在核心目标错配。

CASA-V1 的关键观察：

1. 投影算术通过 smoke test：`drift_pred_after` 被压到预算内，drift gradient 正确填充，denominator branch 自洽；
2. projection-on arm 在 tau=16 单 seed 下明显负向；
3. projection-off control 使用同一份代码却训练健康；
4. `drift_pred_before = d_B^Tu_0` 在 projection-on run 中几乎总是正；
5. 在 tau=16 健康训练中，正的 $d_B^Tu_0$ 很可能就是 learning drift，而不是 harmful stale drift。

所以 V2 的第一原则是：

$$
\boxed{d_B^Tu_0>0 \text{ 不能直接等同于 harmful stale drift amplification。}}
$$

### 1.2 Async RL 的真正算法问题

异步 RL 的根本算法问题不是“policy 离旧 policy 远”本身，而是 policy lag 让 stale trajectories 变成 off-policy data。理论上，off-policy correction 需要 trajectory-level importance sampling ratio：

$$
W(\tau)=\frac{\pi_\theta(\tau\mid x)}{\mu(\tau\mid x)}
$$

它可以分解为 token-level ratios 的乘积：

$$
W(\tau)=\prod_{t=1}^{|\tau|}\frac{\pi_\theta(a_t\mid h_t)}{\mu(a_t\mid h_t)}
$$

当 policy lag 和 horizon 增大时，sequence-level ratio 会进入极端区间，造成高方差、bias/variance tradeoff 和 collapse risk。token-level 或 geometric-mean ratio 在高 policy lag / 长 horizon 下可能结构性不一致，因此 V2 把主对象改为 sequence-level IS boundary。

---

## 2. CASA-V2 的核心 claim

### 2.1 不声称什么

CASA-V2 不声称：

1. 解决完整 async RL；
2. 替代 sequence-level IS / TIS / MIS；
3. 替代 PPO / GRPO 的 ratio clipping；
4. 保证全局 KL stability；
5. 证明所有 behavior-current drift 都有害；
6. 用 Fisher geometry 修复 CASA-V1。

### 2.2 声称什么

CASA-V2 只声称：

> 给定 stale batch 和 optimizer proposed update $u_0$，如果某些 sequence-level IS ratios 已经超出 base IS controller 的安全边界，CASA-V2 会最小修改 $u_0$，使它不再一阶增加这些 boundary violations。

形式化地说，CASA-V2 构造 boundary violation potential $V_B(\theta)$，令：

$$
d_B=\nabla_\theta V_B(\theta)
$$

然后找一个最接近 $u_0$ 的 update $u^\star$，使得：

$$
d_B^\top u^\star\le 0
$$

这不是全局稳定性定理，而是局部、可证、可实验检验的 update-level guard。

---

## 3. 问题设定

设 stale batch 为：

$$
B=\{s_i\}_{i=1}^m
$$

其中第 $i$ 条 response sequence 为：

$$
s_i=(a_{i,1},a_{i,2},\ldots,a_{i,L_i})
$$

对应上下文为：

$$
h_{i,t}
$$

behavior policy 为：

$$
\pi_b
$$

current policy 为：

$$
\pi_\theta
$$

batch 中必须保存 behavior log-prob，且该 log-prob 必须对应实际生成 token 的采样分布，包括 temperature、mask、top-$p$、top-$k$、grammar constraint 等后处理后的分布。否则 IS ratio 的语义不成立。

对每个 token 定义 log-ratio：

$$
r_{i,t}(\theta)=\log\pi_\theta(a_{i,t}\mid h_{i,t})-\log\pi_b(a_{i,t}\mid h_{i,t})
$$

对整条 sequence 定义 sequence log-ratio：

$$
z_i(\theta)=\sum_{t=1}^{L_i}r_{i,t}(\theta)
$$

对应 sequence-level IS ratio：

$$
W_i(\theta)=\exp(z_i(\theta))=\prod_{t=1}^{L_i}\frac{\pi_\theta(a_{i,t}\mid h_{i,t})}{\pi_b(a_{i,t}\mid h_{i,t})}
$$

CASA-V2 的所有控制都基于 $z_i$，而不是 token-average ratio 或 geometric-mean ratio。

---

## 4. IS 安全边界

CASA-V2 不额外发明新的风险边界，而是复用 base async RL controller 的 IS boundary。

设 base method 使用 sequence-level ratio clipping 或 masking 区间：

$$
[w_{\min},w_{\max}]
$$

其中：

$$
0<w_{\min}<1<w_{\max}
$$

在 log-space 中写作：

$$
\ell=\log w_{\min}
$$

$$
u=\log w_{\max}
$$

因此安全区间为：

$$
z_i(\theta)\in[\ell,u]
$$

如果原始训练系统只使用 token-level clipping，而没有 sequence-level boundary，则 CASA-V2 主实验应显式引入 sequence-level boundary，并把它作为唯一新增超参组。推荐优先使用 base TIS/MIS 中已有的 sequence bound，而不是重新调一套 CASA-specific bound。

---

## 5. Boundary Violation Potential

定义 upper violation：

$$
e_i^+(\theta)=[z_i(\theta)-u]_+
$$

定义 lower violation：

$$
e_i^-(\theta)=[\ell-z_i(\theta)]_+
$$

其中：

$$
[x]_+=\max(x,0)
$$

如果 sequence ratio 在安全区间内：

$$
\ell\le z_i(\theta)\le u
$$

则：

$$
e_i^+=e_i^-=0
$$

这条 sequence 对 CASA-V2 完全没有贡献。

定义 batch-level sequence IS boundary violation potential：

$$
\boxed{V_B(\theta)=\frac{1}{2m}\sum_{i=1}^m\left[(e_i^+(\theta))^2+(e_i^-(\theta))^2\right]}
$$

该 potential 的含义是：

$$
\boxed{V_B \text{ 只度量 sequence ratio 越界程度，不度量普通 behavior-current drift。}}
$$

这和 CASA-V1 的 $D_B^\star$ 不同。V1 的 drift proxy 会惩罚任何 fixed-batch behavior-current drift；V2 只惩罚已经越过 IS boundary 的部分，从而避免把正常 learning drift 当成有害 drift。

---

## 6. Violation Gradient

定义：

$$
d_B=\nabla_\theta V_B(\theta)
$$

由于：

$$
\nabla_\theta z_i(\theta)=\sum_{t=1}^{L_i}\nabla_\theta\log\pi_\theta(a_{i,t}\mid h_{i,t})
$$

且 behavior log-prob detach，所以有：

$$
\boxed{d_B=\frac{1}{m}\sum_{i=1}^m\gamma_i\sum_{t=1}^{L_i}\nabla_\theta\log\pi_\theta(a_{i,t}\mid h_{i,t})}
$$

其中：

$$
\gamma_i=[z_i-u]_+-[\ell-z_i]_+
$$

解释：

- 如果 $z_i>u$，说明 current policy 相比 behavior policy 已经过度提高了这条 sequence 的概率，此时 $\gamma_i>0$。
- 如果 $z_i<\ell$，说明 current policy 相比 behavior policy 已经过度降低了这条 sequence 的概率，此时 $\gamma_i<0$。
- 如果 $z_i\in[\ell,u]$，则 $\gamma_i=0$，这条 sequence 不参与 projection。

---

## 7. Proposed Update

CASA-V2 作用在 optimizer 已经计算出的 proposed parameter delta 上，而不是裸梯度上。

定义：

$$
u_0
$$

为当前 optimizer 准备施加的实际参数位移。

例如：

- SGD 中：

$$
u_0=-\eta g
$$

- Adam / AdamW 中，$u_0$ 应该是经过 moment、preconditioner、weight decay、gradient clipping 等处理后的实际 delta。

CASA-V2 不改 actor loss。它是 post-optimizer、pre-apply 的 update projection：

$$
u_0\rightarrow u^\star
$$

---

## 8. CASA-V2 判据

定义 raw violation amplification score：

$$
\boxed{a_B(u_0)=d_B^\top u_0}
$$

根据一阶展开：

$$
V_B(\theta+u_0)=V_B(\theta)+d_B^\top u_0+O(\|u_0\|^2)
$$

如果：

$$
d_B^\top u_0\le0
$$

说明这一步 update 不会一阶增加 sequence boundary violation，直接放行：

$$
u^\star=u_0
$$

如果：

$$
d_B^\top u_0>0
$$

说明这一步 update 会让已经越界的 sequence IS ratio 进一步越界，触发 projection。

注意：CASA-V2 不判断普通 drift：

$$
d_{\mathrm{drift}}^\top u_0>0
$$

而判断 boundary violation：

$$
d_{\mathrm{boundary}}^\top u_0>0
$$

这就是 V2 和 V1 的核心区别：

$$
\boxed{\text{V1 suppresses drift. V2 suppresses boundary violation growth.}}
$$

---

## 9. 约束投影

CASA-V2 使用最简单的欧氏半空间投影。

投影问题为：

$$
\boxed{u^\star=\arg\min_u\frac{1}{2}\|u-u_0\|_2^2\quad\text{s.t.}\quad d_B^\top u\le0}
$$

当：

$$
d_B^\top u_0\le0
$$

时：

$$
u^\star=u_0
$$

当：

$$
d_B^\top u_0>0
$$

且：

$$
\|d_B\|_2^2>\epsilon_H
$$

时：

$$
\boxed{u^\star=u_0-\frac{d_B^\top u_0}{\|d_B\|_2^2}d_B}
$$

如果：

$$
\|d_B\|_2^2\le\epsilon_H
$$

则跳过 projection，并记录 denominator skip。

主方法不使用 Fisher metric。Fisher 版本仅作为 appendix / future work：

$$
u^\star=u_0-\frac{d_B^\top u_0}{d_B^\top M^{-1}d_B}M^{-1}d_B
$$

原因是：V1 的核心问题不是“怎么投影”，而是“投影目标是否有害”。Fisher metric 只能改变投影几何，不能证明 $d_B$ 是正确的 harmful direction。

---

## 10. 理论性质

### Proposition 1：最小欧氏安全投影

设：

$$
d_B\ne0
$$

定义：

$$
u^\star=u_0-\frac{\max(0,d_B^\top u_0)}{\|d_B\|_2^2}d_B
$$

则：

$$
d_B^\top u^\star\le0
$$

并且 $u^\star$ 是所有满足 $d_B^\top u\le0$ 的 update 中，欧氏距离 $\|u-u_0\|_2$ 最小的点。

#### Proof sketch

如果：

$$
d_B^\top u_0\le0
$$

则 $u_0$ 已经可行，最优解显然是 $u^\star=u_0$。

如果：

$$
d_B^\top u_0>0
$$

约束激活。构造拉格朗日函数：

$$
\mathcal L(u,\alpha)=\frac12\|u-u_0\|_2^2+\alpha d_B^\top u
$$

一阶条件：

$$
u-u_0+\alpha d_B=0
$$

所以：

$$
u=u_0-\alpha d_B
$$

约束激活时：

$$
d_B^\top u=0
$$

代入得到：

$$
d_B^\top u_0-\alpha\|d_B\|_2^2=0
$$

因此：

$$
\alpha=\frac{d_B^\top u_0}{\|d_B\|_2^2}
$$

得证。

### Proposition 2：sequence boundary violation 的一阶非增长

若 $V_B$ 在当前点可微，且 CASA-V2 projection 得到 $u^\star$，则：

$$
V_B(\theta+u^\star)=V_B(\theta)+d_B^\top u^\star+O(\|u^\star\|^2)
$$

由 Proposition 1：

$$
d_B^\top u^\star\le0
$$

所以：

$$
\boxed{V_B(\theta+u^\star)\le V_B(\theta)+O(\|u^\star\|^2)}
$$

这说明 CASA-V2 只提供一阶局部控制，不提供全局 stability guarantee。

---

## 11. 算法

```text
Algorithm: CASA-V2 Sequence Boundary Projection

Input:
  stale batch B
  behavior logprobs log pi_b
  current policy pi_theta
  optimizer proposed update u0
  sequence log-ratio bounds [ell, u]
  denominator threshold epsilon_H

1. For each sequence s_i in B:
     z_i = sum_t [log pi_theta(a_i,t | h_i,t)
                  - log pi_b(a_i,t | h_i,t)]

2. Compute boundary violation:
     e_i_plus  = max(z_i - u, 0)
     e_i_minus = max(ell - z_i, 0)

3. Compute violation potential:
     V_B = (1 / 2m) sum_i (e_i_plus^2 + e_i_minus^2)

4. Backprop V_B to obtain:
     d_B = grad_theta V_B

5. Compute:
     a = d_B^T u0
     H = d_B^T d_B

6. If a <= 0:
     u_star = u0

7. Else if H > epsilon_H:
     u_star = u0 - (a / H) d_B

8. Else:
     u_star = u0
     log denominator_skip = 1

9. Apply u_star.
```

---

## 12. 与现有 IS clipping / masking 的关系

CASA-V2 不替代 TIS / MIS。它是一个 update-level guard。

现有 clipping / masking 主要作用在 loss weight 或 sample weight 上。例如 TIS 会把极端 ratio 截断到安全区间内，MIS 会把区间外的样本 mask 掉。这些方法控制训练 objective 中样本的权重，但不一定直接阻止 optimizer update 继续把未来 ratio 推得更极端。

CASA-V2 关注的是：

$$
\text{这一步 update 会不会让越界 ratio 更越界？}
$$

因此它是对 IS controller 的补充，而不是替代。

最推荐的组合是：

$$
\text{Base async RL with sequence TIS/MIS}+\text{CASA-V2 boundary projection}
$$

其中 CASA-V2 使用和 base sequence TIS/MIS 相同的 $[\ell,u]$。

---

## 13. 为什么 CASA-V2 不过度设计

CASA-V2 主方法只有三个对象：

$$
z_i
$$

$$
V_B
$$

$$
u^\star
$$

它不包含：

- Fisher-derived metric；
- risk-adaptive budget；
- learned gate；
- layer-wise active set；
- multi-version CASA-k；
- advantage-aware heuristic；
- $\Omega_B$；
- token-level Huberized K3 projection。

所有复杂组件都不进入主文方法。

这使得 paper story 很清楚：

$$
\boxed{\text{V1 的错误是压制普通 drift；V2 只压制 sequence IS boundary violation growth。}}
$$

---

## 14. 和 CASA-V1 的关键区别

| 维度 | CASA-V1 | CASA-V2 |
|---|---|---|
| 控制对象 | fixed-batch behavior-current drift $D_B^\star$ | sequence IS boundary violation $V_B$ |
| 是否干预 in-bound drift | 会 | 不会 |
| 触发信号 | $d_B^{\star\top}u_0>b$ | $d_B^\top u_0>0$，且 $d_B$ 只来自越界 sequence |
| 主要失败风险 | 把 learning drift 当 harmful drift | 只在 ratio 越界区间干预，风险更窄 |
| 主投影几何 | Euclidean / planned Fisher | Euclidean only |
| budget | fixed / risk-adaptive | 无 budget，零一阶增长 |
| 方法复杂度 | 中高 | 低 |

---

## 15. 实现细节

### 15.1 sequence log-ratio 计算

必须包含 response 的所有有效 token，推荐包含 EOS。否则 termination probability drift 没有被计入。

$$
z_i=\sum_{t=1}^{L_i}\left[\log\pi_\theta(a_{i,t}\mid h_{i,t})-\log\pi_b(a_{i,t}\mid h_{i,t})\right]
$$

所有 log-prob 计算使用 FP32 accumulation。

### 15.2 behavior log-prob

behavior log-prob 必须 detach：

$$
\nabla_\theta\log\pi_b(a_{i,t}\mid h_{i,t})=0
$$

如果 batch 混有多个 behavior versions，则每个 sequence 必须使用自己的 behavior log-probs，而不是统一 $\pi_b$。

### 15.3 proposed update $u_0$

$u_0$ 必须是 optimizer 实际 proposed delta。

对 AdamW，需要在 optimizer state 更新后或临时 step 中构造真实 delta，然后在 apply 前做 projection。

### 15.4 denominator branch

实现中使用 strict branch：

$$
H=\|d_B\|_2^2
$$

若：

$$
H\le\epsilon_H
$$

则 skip，不使用：

$$
\frac{1}{H+\epsilon}
$$

作为理论公式。

### 15.5 projection logging

必须记录：

$$
V_B
$$

$$
d_B^\top u_0
$$

$$
d_B^\top u^\star
$$

$$
\|u_0\|_2
$$

$$
\|u^\star-u_0\|_2
$$

$$
\text{projection rate}
$$

$$
\text{boundary violation rate}=\frac1m\sum_i\mathbf 1[z_i\notin[\ell,u]]
$$

---

## 16. 实验设计

V2 的实验必须保持极简。主实验只需要四组。

| 组别 | 目的 |
|---|---|
| baseline async GRPO/PPO | 主对照 |
| CASA-V1 raw drift projection | 负对照，证明旧定义会伤害 learning |
| CASA-V2 boundary projection | 主方法 |
| CASA-V2 logging-only | 排除额外 forward/backward 或 logging 路径造成影响 |

需要至少两个 staleness regime。

| Regime | 目标 |
|---|---|
| tau16 | 验证 do-no-harm |
| tau64 或更高 | 验证 high-staleness stability gain |

实验逻辑：

$$
\boxed{\text{tau16: do no harm}}
$$

$$
\boxed{\text{tau64: reduce instability without hurting eval}}
$$

---

## 17. 指标

### 17.1 主任务指标

$$
\text{eval best}
$$

$$
\text{eval last}
$$

$$
\text{area under eval curve}
$$

### 17.2 稳定性指标

$$
\text{actor/ppo\_kl max}
$$

$$
\text{actor/grad\_norm p95}
$$

$$
\text{actor/grad\_norm max}
$$

$$
\text{actor/entropy max}
$$

$$
\text{response\_length/clip\_ratio last}
$$

$$
\text{KL spike count}
$$

### 17.3 CASA-V2 专属指标

$$
V_B
$$

$$
\text{boundary violation rate}
$$

$$
d_B^\top u_0
$$

$$
d_B^\top u^\star
$$

$$
\text{projection rate}
$$

$$
\frac{\|u^\star-u_0\|_2}{\|u_0\|_2}
$$

### 17.4 成本指标

$$
\text{tokens/s}
$$

$$
\text{actor update time}
$$

$$
\text{GPU memory}
$$

---

## 18. 成功标准

### 18.1 tau16 do-no-harm

CASA-V2 在 tau16 上必须满足：

$$
\text{eval last}_{\mathrm{V2}}\ge\text{eval last}_{\mathrm{baseline}}-\delta_{\mathrm{eval}}
$$

同时不增加：

$$
\text{grad\_norm spike}
$$

$$
\text{ppo\_kl spike}
$$

$$
\text{entropy spike}
$$

如果 tau16 仍然明显负向，则 V2 失败。

### 18.2 tau64 stability gain

在 tau64 或更高 staleness 下，CASA-V2 应该满足至少两类收益。

第一，稳定性改善：

$$
\text{KL spike count}\downarrow
$$

$$
\text{grad\_norm p95/max}\downarrow
$$

$$
\text{entropy spike}\downarrow
$$

第二，主任务不下降，最好提升：

$$
\text{eval last}\uparrow
$$

$$
\text{eval best}\ge\text{baseline}-\delta_{\mathrm{eval}}
$$

### 18.3 机制闭环

必须证明：

$$
d_B^\top u_0>0
$$

时 projection 后：

$$
d_B^\top u^\star\le0
$$

并且 $V_B$ 的后续增长率或 spike 下降。

如果只降低 $V_B$，但 eval 和稳定性指标不改善，则说明 boundary violation target 可能不是真正的 failure cause。

---

## 19. Falsification Criteria

CASA-V2 应该有明确证伪标准。

以下任一情况成立，都应判定 V2 主假设失败：

1. tau16 上 projection rate 很高，并且 eval 明显下降；
2. tau64 上 $V_B$ 被压低，但 KL / grad / entropy spike 不下降；
3. tau64 上稳定性改善来自整体 update norm 下降，而不是方向性 boundary projection；
4. scalar damping 与 CASA-V2 表现相同或更好；
5. $d_B^\top u_0>0$ 与后续 instability 没有相关性；
6. projection 删除的分量与 actor useful gradient 高度对齐，导致学习被压制。

这让方法 claim 清楚、证据链可检验，也可被明确反驳。

---

## 20. 必要 Ablation

只做三个 ablation，不扩展成 controller stack。

### Ablation 1：raw drift vs boundary violation

比较：

$$
D_B^\star
$$

和：

$$
V_B
$$

目的：证明 V2 修复了 V1 的 learning drift 混淆。

### Ablation 2：token boundary vs sequence boundary

比较：

$$
r_{i,t}
$$

和：

$$
z_i=\sum_t r_{i,t}
$$

目的：验证 sequence-level boundary 是否比 token-level boundary 更符合 high-policy-lag async RL 的 failure mode。

### Ablation 3：projection vs scalar damping

比较 CASA-V2：

$$
u^\star=u_0-\frac{d_B^\top u_0}{\|d_B\|_2^2}d_B
$$

和简单缩放：

$$
u^\star=(1-\lambda)u_0
$$

目的：证明收益来自方向性修正，而不是学习率变小。

---

## 21. Appendix-only 组件

以下内容不进入主方法。

### 21.1 Fisher projection

$$
u^\star=u_0-\frac{d_B^\top u_0}{d_B^\top M^{-1}d_B}M^{-1}d_B
$$

只作为 appendix 或 future work。

### 21.2 Huberized boundary potential

如果 squared hinge 产生极端 gradient，可以探索：

$$
\phi_C(e)=\begin{cases}\frac12 e^2, & 0\le e\le C \\ C(e-\frac12C), & e>C\end{cases}
$$

但这不是主方法。

### 21.3 Periodic projection

例如每 $k$ step 做一次 projection，可以作为 cost ablation，但不能进入主 claim。

---

## 22. 推荐论文摘要

**English abstract draft**

> Asynchronous RL improves throughput by training on stale trajectories, but high policy lag can push sequence-level importance ratios into extreme regimes. CASA-V1 attempted to suppress fixed-batch behavior-current drift amplification, but experiments showed that raw positive drift alignment often corresponds to normal learning rather than harmful instability. CASA-V2 narrows the intervention target: it only acts on sequence-level IS boundary violations. Given a stale batch and an optimizer-proposed update, CASA-V2 constructs a boundary violation potential over out-of-range sequence log-ratios and projects the update onto the nearest half-space that prevents first-order growth of this violation. The method leaves in-bound learning untouched, requires no Fisher metric or adaptive budget, and provides a closed-form projection with a local non-amplification guarantee.

**中文摘要草稿**

> 异步 RL 通过 stale trajectories 提升吞吐，但高 policy lag 会使 sequence-level importance ratios 进入极端区间。CASA-V1 试图压制 fixed-batch behavior-current drift amplification，但实验显示，raw positive drift alignment 往往是正常学习而不是有害不稳定。CASA-V2 将干预目标收窄到 sequence-level IS boundary violation：给定 stale batch 和 optimizer proposed update，CASA-V2 只对越界 sequence log-ratio 构造 violation potential，并把 update 投影到不再一阶增加该 violation 的最近半空间内。该方法不干预安全区间内的学习，不需要 Fisher metric 或 adaptive budget，并具有闭式投影和局部一阶非增长保证。

---

## 23. 参考资料

1. CASA-V1 failure summary: `CASA-v1/reports/milestones/CASA-v1_failure_summary.md`  
   https://github.com/mengyanggithub/CASA/blob/family/CASA-v1/reports/milestones/CASA-v1_failure_summary.md

2. CASA original idea document: `CASA-v1/references/CASA_New_Idea_decoupled_revised_final.md`  
   https://github.com/mengyanggithub/CASA/blob/family/CASA-v1/references/CASA_New_Idea_decoupled_revised_final.md

3. Luke J. Huang, “Is Frontier Asynchronous RL Solved?”  
   https://luk-huang.github.io/personal-website/blog/is-frontier-asynchronous-rl-solved.html

---

# Final One-liner

CASA-V2 不再问：

$$
\text{这一步是否让 current policy 离 behavior policy 更远？}
$$

因为这可能就是学习。

CASA-V2 只问：

$$
\boxed{\text{这一步是否让已经越界的 sequence IS ratio 更越界？}}
$$

如果不是，完全不动；如果是，用最小欧氏投影移除这一阶 violation-growth 分量。
