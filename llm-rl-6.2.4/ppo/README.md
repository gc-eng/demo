# PPO（近端策略优化）— Section 6.2.4.2

> **建议路径**：有评论员的老路，建议放在组基线家族（阶段 3）之后读。
> 完整顺序见 [学习路径.md](../学习路径.md) 阶段 5。

## 一句话

用一个**价值网络（评论员）** 估计基线 `b_n`，再用**裁剪的重要性比**限制每次更新的幅度。
是 LLM RLHF（InstructGPT）最初采用的算法。

## 公式（书中编号）

单轮（上下文老虎机）设定下，PPO 的目标是：

```
J_ppo(θ) = E_{s~D, a~π_old} [ min( ρ(θ)·A , clip(ρ(θ), 1−ε, 1+ε)·A ) ]      (6.13)

ρ(θ) = π_θ(a|s) / π_old(a|s)                                                (6.14)  重要性比
A    = R(s+a) − V(s+a)                                                      (6.16)  优势
R    = R(s+a)                                                               (6.17)  序列奖励
b    = V(s+a)                                                               (6.18)  基线（评论员）
```

书里把整条回答看成"一个动作"，所以 `A_n` 是序列级优势。落到 **LLM 的实际实现**上，
标准做法是把它展开到 token 级：

- 重要性比逐 token 计算：`ρ_t = π_θ(a_t|s_t) / π_old(a_t|s_t)`
- 优势用**逐 token 价值 + GAE(λ)**：`A_t = δ_t + γλ·A_{t+1}`，
  `δ_t = r_t + γV(s_{t+1}) − V(s_t)`
- 序列奖励只在 EOS 位置非零（Eq. 6.12 的稀疏奖励）

这和书中 Eq. 6.18 的 `b = V(s+a)` 是同一思想（用价值做基线），只是粒度更细。

## 实现要点

`ppo/ppo.py`：

1. **双网络**：`policy`（TinyPolicy）+ `value`（ValueCritic），两个优化器。
2. **一批 rollout 做多个 epoch**（`ppo_epochs=2`）：这正是 PPO 的"近端"含义——
   同一批采样多算几次梯度，但靠 clip 防止偏离 `π_old` 太远。
3. **优势标准化**：`(A − mean)/std`，让学习率对奖励尺度不敏感。
4. **KL 惩罚**：`β·k3(π_θ || π_ref)`，`k3 = (r−1) − log r`（Eq. 6.35）。
5. 输出 `clip_frac` 和 `value_loss` 便于诊断：clip_frac 长期为 0 说明更新偏保守。

## 运行

```bash
python example.py                 # GPU，约 10 秒
python example.py --device cpu --steps 60
```

## 实测（两位数加法，150 步）

```
SFT 基座   0.402
PPO        0.525     （评测准确率 38.7% → 52.5%）
```

训练约 3.5 秒，最终与 `ppo/out/curve.png` 一并保存。

## 为什么在本任务上不如 GRPO 系列？

不是 PPO 的算法问题，而是**稀疏奖励 + 小价值网络**的组合很难：
奖励只在 EOS 处出现，价值网络要靠 150 步拟合 4~5 个位置的回报，噪声很大；
组基线方法（GRPO/Dr.GRPO）用同一 prompt 的其它回答做基线，天然低方差。
这正是书中 6.2.4.3 引入 GRPO 的动机。

## 延伸阅读

- Schulman et al. 2017, *Proximal Policy Optimization Algorithms*
- Huang et al. 2024（书中引用的 LLM PPO 细节）
- 与 `kl_regularized/` 对照看：那里的 k3 估计量同样用在 PPO 的奖励上
