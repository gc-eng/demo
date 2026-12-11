# DAPO（Decoupled clip And Dynamic sAmpling Policy Optimization）— Section 6.2.4.4

> **建议路径**：修 GRPO 的病之二。请先读 [grpo/](../grpo/)。
> 完整顺序见 [学习路径.md](../学习路径.md) 阶段 4。

> 注：书的译名"数据分析和处理办公室"是英文缩写 DAPO 被机器音译的误会，原意是
> *Decoupled clip and Dynamic sAmpling Policy Optimization*（解耦裁剪与动态采样策略优化）。

## 一句话

GRPO 的四个工程改进：**非对称裁剪**、**动态采样**、**token 级损失**、**过长过滤**。
重点在于让策略"敢探索"——不要把新发现的高概率正确路径按对称 clip 掐死。

## 公式（书中编号）

DAPO 的核心改动是非对称裁剪（Yu et al. 2025）：

```
clip(ρ_nt, 1−ε_low, 1+ε_high) · Â_nt ,    ε_high = 0.28 > ε_low = 0.2      (6.22)
```

书中说得很清楚：
> "使得在先前模型下概率较低、因而具有较大似然比 ρ 的动作受到的裁剪较少，
> 这可以避免抑制探索并导致'熵崩溃'。"

对称 clip（GRPO 的 `1±0.2`）会**同时**压住上界和下界；
DAPO 把上界放宽到 `1.28`，让 `ρ > 1` 的好 token 更容易被保留。

## DAPO 的四个组件与书中对应

| DAPO 组件 | 书中 | 本实现 |
|---|---|---|
| 非对称裁剪（Decoupled Clip） | Eq. 6.22 | `eps_low=0.2, eps_high=0.28` |
| 动态采样（Dynamic Sampling） | 文中提到"整组全对/全错无信号"（见 6.2.4.3 的组基线讨论） | `dynamic_sampling=True` |
| token 级损失 | 6.2.4.3 脚注 7（对长度归一化的反对意见） | 去掉 `1/|a_j|`，改为全局 token 平均 |
| 过长过滤（Overlong Filtering） | — | 本任务回答长度固定，不触发；代码中留了说明 |

## 实现要点

`dapo/dapo.py`：

```python
keep = (R.max(1).values - R.min(1).values) > 0    # 动态采样：丢掉全对/全错的组
...
clipped = clamp(ratio, 1 - eps_low, 1 + eps_high) * A     # 非对称
obj = min(ratio * A, clipped)
loss = -(obj * mask).sum() / mask.sum()                   # token 级
```

- 输出 `clip_hi` / `clip_lo` / `kept`：观测放宽上界后真正起作用的裁剪比例。
- 基线用 `R − μ_n`（不做 std 归一化），这也是 DAPO 论文的常见配方。
- 动态采样会让每步的有效 prompt 数 `n_eff` 变化，代码里对 `a, b` 同步做了掩码。

## 运行

```bash
python example.py            # 约 8 秒
python example.py --steps 80
```

## 实测（150 步）

```
SFT 基座   0.402
DAPO       0.594
```

与 GRPO（0.602）接近。`kept` 指标说明：训练中期约 5%~10% 的组因为全对或全错被丢掉——
这正是 DAPO 想解决的问题（没有组内方差就没有学习信号）。

## 观察点

1. 训练早期 `kept≈1`（模型还不确定），后期 `kept` 下降，说明动态采样确实在筛数据。
2. `clip_hi` 偶尔非零，说明有 token 的 `ρ` 超过 1.28 而被截断；
   对称裁剪下这些 token 会更早被压住。
3. 把 `eps_high=0.2` 改回对称 → 与 GRPO 接近，可用来验证"解耦裁剪"的单独贡献。

## 延伸阅读

- Yu et al. 2025, *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*
- Liu et al. 2025 (LitePPO)、Xi et al. 2025 (BAPO)：自动调整裁剪比例的后续工作
