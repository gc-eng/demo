# DPO（Direct Preference Optimization）— Section 6.2.4.10

> **建议路径**：建议先读 [posterior_sampling/](../posterior_sampling/) 与 [rlft/](../rlft/)，
> Eq. 6.41 的闭式解就是那里的 `π*`。完整顺序见 [学习路径.md](../学习路径.md) 阶段 6。

## 一句话

不必先拟合奖励模型再 RL：KL 正则化 RL 的**最优解有闭式形式**，
把它代回 Bradley-Terry 模型后，`Z(x)` 正好抵消，
于是可以直接在**偏好对**上优化策略——这就是 DPO（direct alignment）。

## 公式推导（书中编号）

### 1. 起点：KL 正则化的策略学习目标

```
J(π) = E_{x~D, y~π} [ R(x,y) − β log(π(y|x)/π_ref(y|x)) ]                  (6.36)
```

### 2. 改写损失，凑成 KL 的形状

```
L(π) = E[ log(π(y|x)/π_ref(y|x)) − (1/β)R(x,y) ]                          (6.37)
     = E[ log( π(y|x) / ( (1/Z(x)) π_ref(y|x) exp(R/β) ) ) − log Z(x) ]    (6.38)
     = E[ D_KL( π(·|x) || π*(·|x) ) ] − log Z(x)                           (6.40)
```

其中 `Z(x) = Σ_y π_ref(y|x) exp(R(x,y)/β)`（Eq. 6.39）。

### 3. 最优解与反解奖励

```
π*(y|x) = (1/Z(x)) π_ref(y|x) exp(R(x,y)/β)                                (6.41)
R*(x,y) = β log(π*(y|x)/π_ref(y|x)) + β log Z(x)                           (6.42)
```

### 4. 代入 Bradley-Terry

`p*(y_w ≻ y_l|x) = σ(R*(x,y_w) − R*(x,y_l))`，两个 `β log Z(x)` 相消（Eq. 6.43–6.44），
得到可优化的损失：

```
L(θ) = −E log σ( β log(π_θ(y_w|x)/π_ref(y_w|x))
              − β log(π_θ(y_l|x)/π_ref(y_l|x)) )                           (6.45)
```

## 数据从哪来？

本任务没有人工偏好标注。我们用**可验证奖励自动构造偏好对**：
对同一道题采 2 条回答，答对的当 `y_w`、答错的当 `y_l`。
这正是 RLHF 中 "rejection sampling" 构造偏好数据的常用做法。

## 实现要点

`dpo/dpo.py`：

```python
lp_w = seq_logprob(policy, prompt, yw, mw)     # log π_θ(y_w|x)
rp_w = seq_logprob(ref,    prompt, yw, mw)     # log π_ref(y_w|x)
logits = beta * ((lp_w - rp_w) - (lp_l - rp_l))# Eq. 6.45 内部
loss = -F.logsigmoid(logits).mean()
```

- **参考模型不参与求导**：`torch.no_grad()` 包住 `rp_w/rp_l`。
- **长度归一化**：默认 `length_normalize=True`（log-prob 除以序列长度），
  这是 DPO 实现里消除长度偏置的标准做法。
- **跳过无区分度的 batch**：一正一负都没有的 batch 直接返回 0 损失，
  否则 `logits` 全是 0，`-logσ(0)` 会给出无意义的梯度。
- 输出 `pref_acc`：沉默偏好对里 `logits > 0` 的比例，用于诊断。

## 运行

```bash
python example.py                  # 200 步，约 10 秒
python example.py --beta 0.5
```

## 实测（200 步，beta=0.1）

```
SFT 基座   0.402
DPO        0.506（对比脚本 150 步）/ 0.545（单独跑 example.py 200 步）
```

训练过程中 `train reward` 一直显示 0.5，是因为这里报的是**采样回答中答对的原始比例**
（约 50% 的 rollout 是正的），不是 DPO 的优化目标；请以 `eval acc` 为准。

## DPO 的局限（书中明确提到）

> "DPO 的主要缺点是它仅限于从偏好数据中学习，而其他策略梯度方法可以适用于任何奖励函数，
> 包括可验证的（非学成）奖励。"

本实验为了演示 DPO，不得不把"可验证奖励"先转成偏好对；
而 `grpo/` 等方法可以直接吃奖励。这是 DPO 与 RL 方法最本质的差别。

## 自己动手改一改

1. 把 `beta` 调到 0.01 / 1.0：太小接近无约束（可能退化），太大策略几乎不动。
2. 关掉 `length_normalize`：观察长度偏置（模型可能开始偏好短答案）。
3. 把每题的采样数从 2 提到 4，并构造多个偏好对 → 数据效率更高。

## 延伸阅读

- Rafailov et al. 2023, *Direct Preference Optimization*
- 书中 6.2.2.3 的 Bradley-Terry 模型（DPO 的推导起点）
- Huang et al. 2025：用 χ² 散度替代 KL 的 DPO 变体（书中脚注 8）
