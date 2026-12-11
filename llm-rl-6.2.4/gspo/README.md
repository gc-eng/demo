# GSPO（Group Sequence Policy Optimization）— Section 6.2.4.5

> **建议路径**：修 GRPO 的病之一。请先读 [grpo/](../grpo/)，否则不知道它在治什么。
> 完整顺序见 [学习路径.md](../学习路径.md) 阶段 4。

## 一句话

GRPO 用一个**逐 token** 的重要性比，但奖励其实是在**整条序列**上评估的——两者不匹配，
训练不稳定。GSPO 改成**序列级**似然比（带长度归一化），与奖励的粒度对齐。

## 公式（书中编号）

```
J_GSPO = 1/N Σ_n 1/J Σ_j min( ρ_nj·Â_nj , clip(ρ_nj)·Â_nj )                 (6.23)

ρ_nj(θ) = ( π_θ(a_j|s_n) / π_old(a_j|s_n) )^(1/|a_j|)                        (6.24)
        = exp( 1/|a_j| · Σ_t [log π_θ(a_jt|a_j,<t,s_n) − log π_old(...)] )
```

注意 Eq. 6.24 的 `1/|a_j|` 次方：这是**几何平均**，等价于对整条序列的 log 概率取平均后再取指数。
它的作用是让不同长度的序列在裁剪时具有可比幅度（长度越长，原始比值的方差越大）。

## 为什么序列级比更好？

书中点破了 GRPO 的缺陷：
> "重要性采样修正 ρ 被应用于每个 token，尽管奖励是在轨迹层面进行评估的。"

逐 token 的 ρ 每个位置都独立地做一次 `exp(logπ_θ − logπ_old)`，
长序列上会出现很多极端值，梯度方差大；序列级比只有一个数，更稳。

## 实现要点

`gspo/gspo.py`：

```python
L = mask.sum(-1)                                       # 每条序列的有效长度 |a_j|
log_ratio_seq = (nlp - old_lp).sum(-1) / L              # Eq. 6.24 的 log
rho = torch.exp(log_ratio_seq)                          # 序列级标量
obj = min(rho * A, clamp(rho, 1-clip, 1+clip) * A)      # Eq. 6.23
```

- 优势仍用组内标准化（Eq. 6.19）。
- 序列级 `ρ` 让 clip 只作用于"整条回答"这一个数，`clip_frac` 因此通常很低。
- 对照 GRPO：可以只改这一行，看损失方差和准确率的差别。

## 运行

```bash
python example.py
```

## 实测（150 步）

```
SFT 基座   0.402
GSPO       0.555     （在 compare_all 中共用随机源的顺序下；单独跑 example.py 可达 0.60）
```

低于 GRPO（0.602）、RLOO（0.606），说明在本任务上"逐 token vs 序列级"的差别不致命；
论文中 GSPO 的优势主要体现在**大规模 MoE 模型的长序列**训练稳定性上。

## 自己动手改一改

1. 把 `^ (1/L)` 去掉（不归一化） → 长度长的序列 `ρ` 会剧烈波动，通常是训练崩掉。
2. 把 `clip` 从 0.2 调到 0.05 → 序列级比被卡得更死，收敛更慢但更稳。
3. 打印 `rho` 的分布（std 和 99 分位）对比 GRPO 的逐 token 分布。

## 延伸阅读

- Zheng et al. 2025, *Group Sequence Policy Optimization*（Qwen 团队）
- Zheng et al. 2023 (CLICK)：书中引用的逐 token 与序列级重要性权重的讨论
