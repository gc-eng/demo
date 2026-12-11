# REINFORCE++（全局优势标准化）— Section 6.2.4.7

> **建议路径**：组基线家族的最后一块。建议先读 [grpo/](../grpo/) 与 [rloo/](../rloo/)。
> 完整顺序见 [学习路径.md](../学习路径.md) 阶段 3。

## 一句话

RLOO 为**每个 prompt** 单独估计基线，容易在简单 prompt 上过拟合、被奖励欺骗。
REINFORCE++ 改成在**整个 batch 全局**计算均值和标准差，无偏且更稳。

## 公式（书中编号）

书中给出两种变体：

```
变体 A（Eq. 6.29）：全局标准化
    Â_nj = (R_nj − μ) / σ
    μ, σ 来自批内全部 N·J 个样本

变体 B（Eq. 6.30–6.31）：先减组内均值，再做全局标准化
    Ã_nj = R_nj − μ_n              （μ_n 是组内均值，Eq. 6.30）
    Â_nj = (Ã_nj − μ) / σ          （μ, σ 来自全部 Ã，Eq. 6.31）
```

书中评价：
> "在批量内全局计算均值和标准差；这种做法无偏且提升了训练的稳定性。"

## 为什么"全局"比"组内"稳？

- **组内基线**（GRPO/RLOO）：简单 prompt 的组里可能 8 条全对（μ=1），
  优势全为 0，浪费了这些样本；而一旦某条答错，它的优势会被放得很大。
- **全局基线**：所有样本共享一个尺度，简单题和难题的比较被拉到同一把尺子上。
  书中也提醒：这也意味着简单题可能被"整体压制"，需要配合足够大的 batch。

## 实现要点

`reinforce_pp/reinforce_pp.py`：

```python
if variant == "global":
    mu, sd = R.mean(), R.std()                       # Eq. 6.29
    return (R - mu) / (sd + 1e-6)
else:
    A_local = R - R.mean(1, keepdim=True)            # Eq. 6.30
    mu, sd = A_local.mean(), A_local.std()
    return (A_local - mu) / (sd + 1e-6)              # Eq. 6.31
```

- `--variant global|local_then_global` 切换两种估计。
- `use_clip=False` 时退化为纯 REINFORCE（直接用 `logπ·A`，不做重要性修正），
  这也是 REINFORCE++ 论文的默认配置（单步更新，不复用 rollout）。
- 本实现的默认 `use_clip=False`，但保留裁剪代码路径便于对照。

## 运行

```bash
python example.py                                       # 变体 A（全局）
python example.py --variant local_then_global           # 变体 B
```

## 实测（150 步，变体 A）

```
SFT 基座   0.402
REIN++     0.592
```

与 GRPO（0.602）接近。REINFORCE++ 的优点在于**更低的方差**，
在长短序列混合的真实数据集上更明显。

## 自己动手改一改

1. 把 `batch` 从 32 调到 8 → 全局统计量噪声变大，观察曲线是否更抖。
2. 对比打印 `A.abs().mean()`：全局 vs 组内基线的优势幅度相差多少。
3. 打开 `use_clip=True` → 变成"PPO 化"的 REINFORCE++，看是否更稳。

## 延伸阅读

- Hu 2025, *REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models*
- 书中 6.2.4.6 的 RLOO 与 Dr.GRPO
- 与 `rlft/` 的组内 RLOO 基线对照：那里用的是 `R − (ΣR − R)/(K−1)`
