# VinePPO（用中间状态的蒙特卡洛回滚估价值）— Section 6.2.4.8

> **建议路径**：请先读 [ppo/](../ppo/)（对照书中 Figure 6.1 的三种基线）。
> 完整顺序见 [学习路径.md](../学习路径.md) 阶段 5。

## 一句话

GRPO 只用一个组基线，对所有中间 token 一视同仁；PPO 的价值网络可能**有偏**。
VinePPO 利用"语言环境可以从任意中间状态直接重置"这一特性，
**从轨迹中间回滚采样**来估计那个状态的价值——更准，但很慢。

## 书中原文（Figure 6.1）

> "在 [Kazemnejad2025] 中，他们提出了 VinePPO，该方法利用了在基于语言的环境中，
> 可通过重新输入部分上下文直接重置到任意中间状态这一特性；这使得可以从轨迹中的任意状态
> 进行多次蒙特卡洛滚动回放，从而在不拟合价值函数网络（可能存在偏）的情况下，
> 提供更准确的价值估计。然而，该技术速度较慢，且不具备通用性。"

Figure 6.1 对比三种基线估计：
- (a) `b_t = V_MC(s_0)`：只用初始状态的组均值（GRPO 的做法）
- (b) `b_t = V_φ(s_t)`：参数化价值网络（PPO 的做法）
- (c) `b_t = V_MC(s_t)`：**VinePPO** —— 从 `s_t` 回滚 K 次

## 公式

书中没有单独编号，实现对应 Figure 6.1(c)：

```
b_t = V_MC(s_t) = 1/K Σ_k R(s_t + η_k),     η_k ~ π(·|s_t)        （续写采样）
A_t = R(s_0 + a) − b_t                                            （逐 token 优势）
J   = Σ_t A_t · log π(a_t|s_t) / |a|                              （REINFORCE 损失）
```

## 实现要点

`vine_ppo/vine_ppo.py` 的核心是 `vine_value`：

```python
def vine_value(self, prompts_plus_prefix, a, b):
    # 把"提示 + 已生成的前缀"当作新状态，复制 K 次再续写
    rep = prompts_plus_prefix.repeat_interleave(K, 0)
    remain = self.task.max_seq_len - rep.size(1)
    resp, mask = self.policy.sample(rep, remain, temperature=...)
    R = self.task.reward_batch(a.repeat_interleave(K), b.repeat_interleave(K), resp, mask)
    return R.view(B, K).mean(1)          # 蒙特卡洛价值估计
```

- **只在 `checkpoints=(1,2,3)` 这几个位置做回滚**（用 `k_replay=4` 次续写），
  其余位置沿用最终奖励。这是为了控制成本：如果每个 token 都做 K 次续写，
  复杂度是 `O(T·K·L)`，在玩具任务上也会明显变慢。
- `k_replay=1` 时退化为普通 REINFORCE（基线≈最终奖励）。
- 用 REINFORCE 型损失（不做重要性比），因为不复用 rollout。

## 运行

```bash
python example.py                    # 约 10 秒
python example.py --steps 60
```

## 实测（120 步，checkpoints=(1,2,3)，k_replay=4）

```
SFT 基座   0.402
VinePPO    0.525     （评测 41.2% → 52.5%）
```

低于 GRPO 系列，与 PPO（0.525）持平。这符合书中的判断：
VinePPO 的价值估计更准，但**只有几个检查点回滚**，大部分位置的价值仍是近似，
而且 REINFORCE 型更新没有裁剪保护，方差大。

## 关键取舍：准确 vs 成本

| 方法 | 基线 | 需要重置环境 | 成本 |
|---|---|---|---|
| GRPO | 组均值（初始状态） | 否 | 低 |
| PPO | 学出来的 V(s) | 否 | 中（多一个网络） |
| VinePPO | 从 s_t 回滚 K 次 | **是** | 高（T·K 次续写） |

这也解释了脚注 6：蒙特卡洛回溯"对问答系统没问题，但对多轮 RL 很难"。

## 自己动手改一改

1. 把 `checkpoints` 改成 `(1,2,3,4)`（全部位置）→ 准确率可能提升，但训练时间明显变长。
2. `k_replay` 从 4 调到 1 → 看"没有回滚"时是否退化到普通 REINFORCE。
3. 打印每个检查点的 `values[:, t]`，和"真实价值"（用 1000 次 MC 估）对比偏差。

## 延伸阅读

- Kazemnejad et al. 2025, *VinePPO: Refining Credit Assignment in RL Training of LLMs*
- 书中 4.2.4 的多轮 RL 讨论（VinePPO 的"回滚"在多轮里很难做到）
