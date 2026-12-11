# RLOO / Dr.GRPO（留一法基线 / 去掉标准差的 GRPO）— Section 6.2.4.6

> **建议路径**：地基课。先读 [学习路径.md](../学习路径.md) 阶段 1 / 3。
> 无需前置；读完再看 [grpo/](../grpo/) 理解组基线家族的完整脉络。

## 一句话

GRPO 的 `(R−μ)/σ` 除以组内标准差会带来**难度偏差**：极难或极易的 prompt 组内方差很小，
除以一个很小的 σ 会让梯度爆炸。两种修法：RLOO 用**留一法基线**，Dr.GRPO 直接**去掉分母**。

## 公式（书中编号）

```
Dr.GRPO（Eq. 6.25）:
    Â_nj = R_nj − μ_n ,      μ_n = 1/J Σ_j R_nj

RLOO（Eq. 6.26）:
    Â_nj = R_nj − μ_n ,      μ_n = 1/(J−1) Σ_{i≠j} R_ni        （不含自己）

两者只差一个缩放因子（Eq. 6.27–6.28）:
    J/(J−1) · Â_DrGRPO = Â_RLOO
```

推导在书里写得很清楚：把 `J/(J−1)·(R_nj − 组均值)` 展开，
减去 `J/(J−1)` 倍的自己那一项，恰好得到"减去其它 J−1 个样本的均值"。

## 为什么留一法有道理？

如果你自己的回答恰好是对的，组均值会被你自己拉高，基线就"不公平"地高估了——
减去自己，能让基线只反映**其它**回答的水平，减少奖励噪声。
这也是 RLOO（REINFORCE Leave-One-Out, Ahmadian 2024）的原始动机。

## 实现要点

`rloo/rloo.py`：

```python
class RLOO:
    def advantages(self, R):
        if self.cfg["mode"] == "dr_grpo":
            return R - R.mean(1, keepdim=True)                  # Eq. 6.25
        total = R.sum(1, keepdim=True)
        leave_one_out = (total - R) / (J - 1)                   # Eq. 6.26 的 μ_n
        return R - leave_one_out
```

- `mode="rloo"` / `"dr_grpo"` 通过 `--mode` 切换。
- 两者都不做 std 归一化，这正是为了避开难度偏差。
- 保留 PPO 式裁剪比，以便与 GRPO 使用相同的更新框架，差异只来自优势。

## 运行

```bash
python example.py                    # 默认 rloo
python example.py --mode dr_grpo     # Dr.GRPO
```

## 实测（150 步，rloo 模式）

```
SFT 基座   0.402
RLOO       0.606     ← 与 GRPO 并列，且实现最简单
```

与 GRPO（0.602）基本持平。差异小是合理的：本任务的奖励是 0/1，
组内 std 只有在"全对/全错"时才为 0，场景比较温和；
难度偏差在大规模数学数据集（有大量极难题）上才更突出。

## 自己动手验证

1. 构造一个"难度极不均匀"的评测集：混入大量 4 位数加法（全错）和 1 位数加法（全对），
   比较 GRPO 与 Dr.GRPO 的梯度范数。
2. 打印 `adv_abs_mean`：GRPO 在极难组上会异常大，Dr.GRPO/RLOO 不会。

## 延伸阅读

- Ahmadian et al. 2024, *Back to Basics: Revisiting REINFORCE Style Optimization*
- Dr.GRPO：*Understanding R1-Zero-Like Training*
- 书中 6.2.4.7 的 REINFORCE++ 把"组内基线"进一步换成了"全局基线"
