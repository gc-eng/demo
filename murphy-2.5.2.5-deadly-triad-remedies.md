# Murphy 2025 §2.5.2.5：致命三元组及其解决方法

来源：[《强化学习：概述》（博客园中文版）§2.5.2.5–§2.5.2.10，PDF 第 49–51 页](Murphy%202025%20强化学习：概述（博客园中文版）.pdf#page=49)。本文把书中的概述扩展为“论文—问题—具体算法—更新式—适用边界”的学习记录。

> 说明：这些方法解决的是不同层面的不稳定性。目标网络主要让目标变慢；Gradient TD 从目标函数和收敛性出发；双时间尺度让相互依赖的变量错开更新；PQN/LayerNorm 约束函数输出与网络表示。它们不是同一个算法，也不存在一个技巧能无条件消除所有风险。

---

## 1. 致命三元组是什么？

三个要素同时出现时，价值学习可能发散：

1. **函数逼近**：用线性模型或神经网络近似 $V(s)$ 或 $Q(s,a)$；
2. **自举**：用当前价值估计构造目标，例如 TD 或 Q-learning；
3. **异策略学习**：采样数据的行为策略 $b$ 与正在评估/优化的目标策略 $\pi$ 不同。

以 Q-learning 为例，朴素目标是：

$$y_t=r_t+\gamma\max_{a'}Q_w(s_{t+1},a').$$

当前预测和目标都依赖同一组 $w$。一次参数更新会改变当前预测，也会改变未来训练目标；函数逼近又使一次更新影响许多状态；异策略数据还可能覆盖与目标策略不同的状态分布。于是可能出现“网络追逐自己的尾巴”。

Baird 的反例说明，即使所有奖励都为 0、真实价值函数也为 0，线性函数逼近 + TD(0) + 异策略数据仍可能使参数发散。相关原始论文是 Richard S. Sutton 的合作者 David Baird 的 **Residual Algorithms: Reinforcement Learning with Function Approximation**（1995）。

---

## 2. 解决方案总览

| 方法 | 代表论文 | 直接处理的对象 | 核心做法 |
| --- | --- | --- | --- |
| 目标网络 | Mnih et al. (2015), DQN | 快速变化的自举目标 | 在线网络学习，冻结/慢更新的目标网络产生标签 |
| Gradient TD | Sutton et al. (2009); Maei (2011) | 异策略线性价值学习的收敛性 | 最小化 MSPBE 等明确目标，引入辅助权重消除 double-sampling 问题 |
| 双时间尺度 | Konda & Tsitsiklis (2000); Borkar (1997); Yu (2017) | 互相依赖的参数更新 | 让辅助变量比主价值参数快（或按算法定义使用快/慢时间尺度） |
| LayerNorm / PQN | Ba et al. (2016); Ball et al. (2023)；Murphy 文中记为 [PQN] | 非线性评论员的输出爆炸 | 归一化中间表示、约束最终层权重和网络宽度 |
| Chain of Value Functions | Schmitt (2022) | 价值估计的传播与稳定性 | 用一串价值函数逐级逼近长期回报，而非一次跨越很长时域 |
| 过参数化线性逼近 + 目标网络 | Che et al. (2024) | 神经网络 TD 的稳定性 | 把目标网络与可分析的过参数化线性结构结合 |
| 拆掉三元组的一项 | Sutton & Barto；经典 TD/MC/SARSA | 根本性回避 | 表格化、蒙特卡罗、同策略学习分别移除一个要素 |

---

## 3. 目标网络：DQN 的具体做法

### 3.1 论文

- Mnih et al. (2015), **Human-level control through deep reinforcement learning**, *Nature*。
- 论文：[Nature 2015](https://doi.org/10.1038/nature14236)。

DQN 的关键工程贡献之一是把“用于预测的在线网络”和“用于生成标签的目标网络”分开。它还配合经验回放使用，但经验回放本身主要改善样本相关性，不等于单独解决致命三元组。

### 3.2 更新方式

在线网络记为 $Q(s,a;w)$，目标网络记为 $Q(s,a;\bar w)$。对一个转移 $(s_t,a_t,r_{t+1},s_{t+1})$，目标为：

$$y_t=r_{t+1}+\gamma(1-d_{t+1})\max_{a'}Q(s_{t+1},a';\bar w),$$

其中 $d_{t+1}=1$ 表示到达终止状态。最小化：

$$L(w)=\mathbb{E}\left[(y_t-Q(s_t,a_t;w))^2\right].$$

梯度只更新在线网络：

$$w\leftarrow w-\alpha\nabla_w L(w).$$

### 3.3 目标网络如何更新？

**硬更新（DQN 原始做法）**：每隔 $C$ 个环境步：

$$\bar w\leftarrow w.$$

在两个复制时刻之间，$\bar w$ 固定，在线网络面对的是相对稳定的标签。

**软更新（常见扩展）**：每一步使用指数移动平均：

$$\bar w\leftarrow \rho\bar w+(1-\rho)w,$$

其中 $\rho$ 接近 1。它使目标连续变化，但变化速度慢。

### 3.4 它解决了什么，没解决什么？

- 解决/缓解：同一网络同时改变预测值和训练标签造成的目标漂移。
- 没有彻底消除：异策略分布、函数逼近误差、过估计偏差、分布外状态上的错误泛化。
- 实践注意：$y_t$ 计算时必须 `detach`/停止梯度；否则梯度会错误地流入目标网络。

双网络的核心不是“网络数量多”，而是**目标网络在一段时间内不跟着每个梯度步骤立即变化**。

---

## 4. Gradient TD：以 GTD2/TDC 为例

### 4.1 论文

- Sutton, Szepesvári, Maei (2009), **A Convergent O(n) Algorithm for Off-policy Temporal-Difference Learning with Linear Function Approximation**, *NIPS 2008*（Murphy 记为 [Sutton2008]）。
- Sutton, Maei, Precup, Bhatnagar, Silver, Szepesvári (2009), **Fast Gradient-Descent Methods for Temporal-Difference Learning with Linear Function Approximation**, *ICML 2009*（GTD2 与 TDC 在这篇中提出）。
- Maei (2011), **Gradient Temporal-Difference Learning Algorithms**, PhD thesis, University of Alberta。
- Ghiassian et al. (2020), **A Survey of Gradient-Based Approaches for Reinforcement Learning**，综述类文献（具体卷期以期刊页面为准）。

这里的“Gradient TD”不是给普通 TD 多加一个梯度，而是构造一个**真正可优化的目标函数**，典型目标是均方投影贝尔曼误差（MSPBE）。

### 4.1.1 名词全称

- **GTD**：**Gradient Temporal-Difference**，梯度时序差分；
- **GTD2**：**Gradient Temporal-Difference 2**，第二版梯度时序差分。这里的“2”是算法变体编号，不是“两步自举”；
- **TDC**：**Temporal-Difference with Correction**，带校正的时序差分；
- **MSPBE**：**Mean-Squared Projected Bellman Error**，均方投影贝尔曼误差。

三者的目标相同（线性函数逼近下收敛到 MSPBE 的固定点），区别只在如何估计梯度：GTD 是 \(O(n)\) 的早期版本，GTD2 是对 MSPBE 梯度做代数重排的变体，TDC 保留普通 TD 主项再加一个校正项。

### 4.2 线性价值函数和重要性采样

先看线性价值函数：

$$V_\theta(s)=\theta^\top\phi(s),$$

其中 $\phi(s)$ 是特征向量。定义：

$$\delta_t=r_{t+1}+\gamma\theta_t^\top\phi_{t+1}-\theta_t^\top\phi_t,$$

$$\rho_t=\frac{\pi(a_t|s_t)}{b(a_t|s_t)}.$$

$\rho_t$ 是从行为策略校正到目标策略的 importance-sampling 比率；若是 on-policy，$\rho_t=1$。

普通 off-policy TD(0) 大致更新为：

$$\theta_{t+1}=\theta_t+\alpha\rho_t\delta_t\phi_t.$$

它可能发散，因为该更新并不等价于在某个稳定的全局目标上做普通梯度下降。

### 4.3 GTD2 的两套参数

GTD2 使用主参数 $\theta$ 和辅助参数 $w$。一种常见写法为：

$$\delta_t=r_{t+1}+\gamma\theta_t^\top\phi_{t+1}-\theta_t^\top\phi_t,$$

$$w_{t+1}=w_t+\beta\left(\rho_t\delta_t-\phi_t^\top w_t\right)\phi_t,$$

$$\theta_{t+1}=\theta_t+\alpha\left(\phi_t-\gamma\rho_t\phi_{t+1}\right)(\phi_t^\top w_t).$$

不同论文/实现会把 $\rho_t$ 放在略有不同的位置，或使用 eligibility trace；阅读代码时应以该实现的目标函数和更新式为准。核心结构不变：

- $w$ 估计与 MSPBE 梯度有关的辅助量；
- $\theta$ 沿真正可分析的梯度方向更新；
- $w$ 通常使用较大的步长 $\beta$，先快速跟踪；
- $\theta$ 使用较小的步长 $\alpha$，慢速更新。

### 4.4 TDC 的典型更新

TDC（Temporal-Difference with Correction）也维护 $\theta,w$。常见形式为：

$$\delta_t=r_{t+1}+\gamma\theta_t^\top\phi_{t+1}-\theta_t^\top\phi_t,$$

$$w_{t+1}=w_t+\beta\left(\rho_t\delta_t-\phi_t^\top w_t\right)\phi_t,$$

$$\theta_{t+1}=\theta_t+\alpha\left[\rho_t\delta_t\phi_t-\gamma\rho_t\phi_{t+1}(\phi_t^\top w_t)\right].$$

与普通 TD 相比，最后一项是关键的**校正项**；它修正了直接使用 TD 误差作为梯度时遗漏的部分。

### 4.5 何时使用？

Gradient TD 的理论优势主要针对：

- 线性函数逼近；
- 明确的目标策略与行为策略；
- 可计算 importance ratio；
- 需要 off-policy 稳定性和收敛保证的价值评估。

它不等于“把 DQN 的 MLP 换成 GTD2 就自动稳定”。深度非线性函数逼近、连续动作、截断 importance ratio 和大规模经验回放都会引入额外问题。

---

## 5. 双时间尺度：为什么要两个学习率？

### 5.1 论文

- Konda & Tsitsiklis (2000), **Actor-Critic Algorithms**, *NIPS 2000*。
- Borkar (1997), **Stochastic Approximation with Two Time Scales**, *Systems & Control Letters*。
- Yu (2017), **On Convergence of Some Gradient-Based Temporal-Difference Algorithms**, 讨论 GTD 类算法的双时间尺度收敛。
- Zhang et al. (2019)、Hong et al. (2023)：进一步研究双时间尺度/双层优化的强化学习算法。

### 5.2 在 GTD 中如何做？

仍以 $\theta$ 为价值参数、$w$ 为辅助参数：

$$w_{t+1}=w_t+\beta_t f(w_t,\theta_t,x_t),$$

$$\theta_{t+1}=\theta_t+\alpha_t g(w_t,\theta_t,x_t).$$

要求辅助变量比主变量快，典型条件是：

$$\sum_t\alpha_t=\sum_t\beta_t=\infty,
\quad \sum_t(\alpha_t^2+\beta_t^2)<\infty,
\quad \frac{\alpha_t}{\beta_t}\to0.$$

最后一个条件表示：$\beta_t$ 的时间尺度更快，$w$ 近似已经跟上当前 $\theta$ 后，$\theta$ 才进行较慢的更新。

实践中常用：

$$\alpha_t=\frac{\alpha_0}{(t+1)^{p}},\qquad
\beta_t=\frac{\beta_0}{(t+1)^{q}},
$$

并选择 $p>q$，使 $\alpha_t/\beta_t\to0$。深度学习实现中也可能使用固定学习率，但这时更多是经验性稳定化，而不是直接满足随机逼近理论。

### 5.3 与目标网络的关系

二者相似但不相同：

- 目标网络：显式维护一个慢网络，通常周期复制或 EMA；
- 双时间尺度：让相互耦合的变量使用不同更新速度；
- 目标网络可以看成工程上非常直观的时间尺度分离，但不能简单说它等价于所有双时间尺度理论。

---

## 6. LayerNorm 与 PQN：约束非线性评论员

### 6.1 相关论文

- Ba, Kiros & Hinton (2016), **Layer Normalization**，[arXiv:1607.06450](https://arxiv.org/abs/1607.06450)。
- Ball et al. (2023)，Murphy 文中引用其关于 LayerNorm 抑制外推过估计的实验；书中图 2.7 对应该工作。
- Murphy 2025 文中将理论结果标作 **[PQN]**，并说明它研究非线性 TD 在异策略条件下的收敛条件。原文没有在该节展开完整书目信息，因此这里保留书中的简称，不把它误写成某个未经核实的论文全名。

### 6.2 网络结构

书中给出的典型评论员形式是：

$$Q(s,a|w,\theta)=w^\top\operatorname{ReLU}\bigl(\operatorname{LayerNorm}(f(s,a;\theta))\bigr).$$

其中：

- $f(s,a;\theta)$：倒数第二层特征；
- LayerNorm：对每个样本的特征维度归一化；
- $w$：最后一层权重；
- $\theta$：前面网络的参数。

如果归一化后的特征范数有界，例如：

$$\left\|\operatorname{LayerNorm}(f(s,a;\theta))\right\|\le 1,$$

则：

$$|Q(s,a)|=|w^\top h(s,a)|
\le \|w\|\,\|h(s,a)\|
\le \|w\|.$$

因此，只要最终层 $\|w\|$ 也被约束，Q 输出就不会仅因为中间特征无限放大而爆炸。

### 6.3 书中列出的三个条件

Murphy 对 PQN 结果的概括是：

1. 最终层权重有界，例如使用 $\ell_2$ 归一化或文中提到的 AdamW 约束；
2. 倒数第二层足够宽，能表达真实函数；
3. 评论员输入具有有界范数，例如使用 LayerNorm 或 RMSNorm。

这是一类理论条件，不是“在任意网络上加一层 LayerNorm 就保证收敛”。它要求网络结构、权重约束、输入范围和训练设置与理论假设相符。

### 6.4 具体训练时怎么做？

一个可操作的版本是：

1. 在 Q 网络倒数第二层输出后加入 `LayerNorm`；
2. 用有界或归一化的最终层权重，例如显式投影到 $\|w\|\le B$ 的球内；
3. 对输入状态和动作做有界化/标准化；
4. 仍使用 TD/Q-learning 目标，但监控 Q 值、TD 误差和最终层范数；
5. 将 LayerNorm 稳定化与目标网络、合理学习率分开做消融，不能把所有收益归因于单一组件。

---

## 7. 其他论文方向

### 7.1 Chain of Value Functions

Murphy 引用 Schmitt (2022) 的“链式价值函数”思路。直觉是：不要让一个价值函数一次性承担非常长的回报传播，而是使用多个中间价值函数，让信息分阶段传递。它试图降低长时域自举的难度，但需要额外的价值头、训练目标和调度设计；不能当作普通 DQN 的一个简单超参数。

### 7.2 过参数化线性函数逼近 + 目标网络

Murphy 还引用 Che et al. (2024) 关于目标网络与过参数化线性函数逼近结合的理论工作。其研究方向是：保留目标网络带来的慢目标，同时利用过参数化线性模型的可分析结构研究 TD 稳定性。这类理论结果通常针对特定模型、数据分布和学习率条件，不能直接推广为任意深度 DQN 的保证。

---

## 8. 直接移除三元组中的一项

### 8.1 移除函数逼近：表格方法

对每个 $(s,a)$ 单独保存 Q 值：

$$Q(s,a)\leftarrow Q(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right].$$

小型有限 MDP 中，表格 Q-learning 在适当访问和学习率条件下可以收敛。代价是状态空间稍大就无法存储和泛化。

### 8.2 移除自举：蒙特卡罗方法

等回合结束后计算实际回报：

$$G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1},$$

再更新：

$$\theta\leftarrow\theta+\alpha\bigl[G_t-V_\theta(s_t)\bigr]\nabla_\theta V_\theta(s_t).$$

它不使用当前价值估计作为目标，因此移除了自举；但需要等待回合结束，且回报方差通常更大。

### 8.3 移除异策略：同策略 TD/SARSA

SARSA 使用实际执行的下一动作 $a_{t+1}$：

$$Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\left[r_{t+1}+\gamma Q(s_{t+1},a_{t+1})-Q(s_t,a_t)\right].$$

如果行为策略和目标策略相同，就不再是 off-policy。代价是不能像 Q-learning 那样直接用一批由旧策略收集的数据来学习当前目标策略。

---

## 9. 实践选择顺序

1. **小型表格 MDP**：先用表格 Q-learning/SARSA，确认环境和奖励没有问题；
2. **深度 off-policy Q 学习**：至少使用目标网络、终止状态 mask、梯度裁剪和 Q/TD 误差监控；
3. **异策略线性价值评估**：考虑 GTD2/TDC，并正确计算 importance ratio；
4. **需要更强理论可解释性**：采用 Gradient TD 或满足双时间尺度条件的算法；
5. **非线性评论员输出爆炸**：尝试 LayerNorm/RMSNorm、最终层权重约束和目标网络，并做消融；
6. **任何稳定化改动**：固定随机种子和小型基准环境，比较 Q 值范围、TD 误差、回报、发散率和样本效率。

## 10. 最终记忆框架

- **目标网络**：让标签慢下来；
- **Gradient TD**：让 off-policy 更新对应明确的可优化目标；
- **双时间尺度**：让辅助变量先跟上，主变量慢慢更新；
- **LayerNorm/PQN**：让评论员输入和输出有界；
- **表格/MC/SARSA**：直接移除函数逼近、自举或异策略中的一个；
- **没有万能补丁**：每种方法的保证都依赖模型、数据分布、步长和网络假设。

> **一句话总结：**致命三元组的解决不是“找到一个神奇的稳定器”，而是分别控制目标漂移、异策略梯度、更新时间尺度和函数输出范围，或者干脆移除三元组中的一个要素。

## 参考资料

- Mnih et al. (2015), [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236)。
- Sutton et al. (2009), [A Convergent O(n) Temporal-Difference Algorithm](https://proceedings.neurips.cc/paper/2008/hash/e209-Abstract.html)（会议页面标题/年份可能随版本标注略有差异）。
- Ba, Kiros & Hinton (2016), [Layer Normalization](https://arxiv.org/abs/1607.06450)。
- Murphy, [Reinforcement Learning: An Overview](https://arxiv.org/)（本地 PDF 中文译本为本文的直接来源）。
