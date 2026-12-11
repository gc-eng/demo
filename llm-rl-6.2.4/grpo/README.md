# GRPO（Group Relative Policy Optimization）— Section 6.2.4.3

> **建议路径**：组基线家族成员。建议先读 [rloo/](../rloo/)（最简形式）再回到这里。
> 完整顺序见 [学习路径.md](../学习路径.md) 阶段 3。

## 一句话

**不要评论员**：对每个 prompt 采一组（通常 8 条）回答，用**组内均值**当基线、
**组内标准差**做归一化，直接用组相对优势更新策略。
DeepSeekMath / DeepSeek-R1-Zero 用的就是这个算法。

## 公式（书中编号）

```
A_nj = (R_nj − μ_n) / σ_n ,  μ_n = mean_j(R_nj), σ_n = std_j(R_nj)       (6.19)

ρ_njt = π_θ(a_jnt | a_jn,<t, s_n) / π_old(a_jnt | a_jn,<t, s_n)           (6.20)  逐 token 比

J = 1/N Σ_n 1/J Σ_j 1/|a_j| Σ_t min( ρ·Â , clip(ρ,1−ε,1+ε)·Â )           (6.21)
```

三个关键点：

1. **基线是组均值**而非价值网络：不需要训练评论员，省一半内存与时间。
2. **标准化** `(R−μ)/σ`：书中指出这能"校准"奖励——难题的组均值很低，
   但只要它比同组其它回答好，仍然会产生更新（Balashankar 2025; Mroueh 2025）。
3. **按序列长度归一化** `1/|a_j|`：防止长序列在损失中占主导（但脚注 7 也指出有争议，
   后来的 Dr.GRPO 干脆去掉了它）。

## 实现要点

`grpo/grpo.py`：

- 采样用 `common.model.group_rollout`：每个 prompt 复制 `J` 次一次性采样，
  再 reshape 成 `[N, J, T]`，矢量化、无循环。
- `advantages()` 里保留 `std_normalize` 开关：置 `False` 即变成 Dr.GRPO（Eq. 6.25），
  方便在 `rloo/` 目录里做对照。
- KL 惩罚用 k3 估计量（Eq. 6.35），`kl_coef=0.01`。
- 默认 `lr=5e-5`、`temperature=0.7`、`J=8`——这是本任务上实测最稳的组合
  （更大的 lr 会明显退化，见下方"调参记录"）。

## 运行

```bash
python example.py                    # 约 8 秒（含首次 SFT 基座训练）
python example.py --steps 80
```

## 实测（150 步）

```
SFT 基座   0.402
GRPO       0.602     ← 与 RLOO(0.606) 并列第一梯队
```

曲线主要在前 60 步上升，之后在 57%~60% 之间震荡，是组基线方法的典型样子。

## 调参记录（在同一基座上实测）

| lr | temperature | 150~400 步后 |
|---|---|---|
| 1e-3 | 1.0 | 0.18~0.25 ❌ 退化 |
| 3e-4 | 0.7 | 0.40 左右 |
| 1e-4 | 1.0 | 0.39 左右 |
| **5e-5** | **0.7** | **0.60 左右 ✅** |

结论：这个 2.8 万参数的小模型对 lr 非常敏感，5e-5 是甜点。

## 自己动手改一改

1. 把 `std_normalize=False`、去掉长度归一化 → 看是否更接近 Dr.GRPO 的稳定曲线。
2. 把 `n_group` 从 8 改成 2 或 16 → 观察组内方差的收益与成本。
3. 用 `--steps 1` 检查首步：此时 `ρ=1`，损失应接近 0（用作正确性自检）。

## 延伸阅读

- Shao et al. 2024 (DeepSeekMath), DeepSeek-R1 report
- Dr.GRPO（`rloo/` 目录有对照实现）
- 书中 6.2.4.5 GSPO 指出了 GRPO 逐 token 重要性比与序列级奖励不匹配的问题
