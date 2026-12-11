# Section 6.2.4：单轮 LLM 强化学习算法（从零实现）

对应 Murphy 2025《Reinforcement Learning: An Overview》第 6.2.4 节（中文版 PDF 第 175–182 页）。

> **第一次来？先读 [学习路径.md](学习路径.md)。**
> 书的节号顺序（PPO→GRPO→DAPO→…）不是最优学习顺序——这 12 个算法其实是四个旋钮的组合，
> 该文档给出「先建地图 → 逐个拧旋钮」的 6 阶段路径，每步只引入一个新变量。

**每个算法一个目录**，目录内都有：

| 文件 | 内容 |
|---|---|
| `README.md` | 算法介绍：问题、公式（书中编号）、实现要点、实验结果、延伸阅读 |
| `<算法>.py` | 纯 PyTorch 实现（不含训练循环，只含优势/损失/更新逻辑，便于对照公式） |
| `example.py` | 可直接运行的使用示例：训练 + 评测 + 出图 + 保存权重 |

## 任务设定（所有算法共用）

书中 6.2.4.1 的问题是"单轮上下文老虎机"：只存在一个初始状态 `s`（提示），
动作是整条回答 `a`，奖励 `R(s,a)` 只在结束时给出（Eq. 6.12）。
为了让 12 个算法能在单卡几十秒内跑完并直接横向对比，这里用了一个**极其精简但设定完全一致**的替代任务：

- **任务**：两位数加法，如提示 `"12+34="`，回答 `"46<eos>"`（`n_digits=3` 可切换成三位数）
- **词表**：15 个 token（`<pad> <eos> <bos> 0-9 + =`）
- **策略**：字符级 GRU 语言模型，约 2.8 万参数（`common/model.py: TinyPolicy`）
- **奖励**：答案完全正确得 1，否则 0 —— **可验证奖励**，与数学/代码 RLFT 的设定一致
- **基座**：先用答案做最大似然预训练（SFT），得到 `π_ref`。
  这是真实 RLFT 流程的第一步，也让奖励在初始策略下非全 0（否则没有梯度信号）

所有算法都从**同一个缓存的 SFT 基座**出发（`common/_cache/`），使用**同一套评测题**
（512 道固定种子题，贪心解码），所以准确率曲线可以直接横向比较。

## 快速开始

```bash
# 环境：只需要 torch（本项目在 torch 2.10 + RTX 5090 上验证）
PY=/home/ubuntu/miniconda3/envs/gemma4-rl/bin/python

$PY grpo/example.py            # 单个算法：训练 + 出图 + 保存权重
$PY compare_all.py             # 全部算法对比图（约 1~2 分钟）
$PY compare_all.py --steps 80  # 缩短训练
```

每个 `example.py` 都支持 `--device cpu|cuda`、`--steps N`、`--seed S`，
输出保存在各自目录的 `out/` 下（`final_model.pt`、`config.json`、`metrics.json`、`curve.png`）。

## 实测结果（同一个基座、同一评测集、150 步，seed=0）

`compare_all.py` 的完整输出（SFT 基座 = 0.395）：

| 算法 | 150 步后 | 一句话说明 |
|---|---|---|
| **RLOO** | **0.606** | 留一法基线，无 std 归一化 |
| **GRPO** | 0.602 | 组内标准化优势，无评论员 |
| **KL-GRPO** | 0.602 | GRPO + 显式 KL(beta=0.05) |
| **DAPO** | 0.594 | 非对称裁剪 + 动态采样 |
| **REINFORCE++** | 0.592 | 全局优势标准化 |
| **GSPO** | 0.555 | 序列级重要性比 |
| **RLFT（前向 KL）** | 0.531 | 摊销后验采样 |
| **PPO** | 0.525 | 价值网络 + GAE |
| **VinePPO** | 0.525 | 中间状态回滚估价值 |
| **DPO** | 0.506 | 从构造的偏好对直接优化 |

> ⚠️ 这只是**教学用的极小模型**（96 维隐层、2.8 万参数）在 150 步内的结果，差几个百分点不代表算法优劣。
> 例如 PPO 需要更充分的训练和更好的价值函数才能追平组基线方法；VinePPO 只在少数检查点做回滚，
> 价值估计仍是近似的。另见文末"复现说明"。

另一个很有说服力的实验是**推理时缩放**（不需要任何训练）：同一个基座，
best-of-N 的准确率随 N 从 17%（N=1）涨到 99%（N=32）——见 `posterior_sampling/example.py`。

## 目录结构

```
llm-rl-6.2.4/
├── common/                 # 共享组件：玩具环境、模型、训练循环
│   ├── toy_env.py          #   单轮 MDP、奖励（Eq. 6.10–6.12）
│   ├── model.py            #   TinyPolicy / ValueCritic / 组采样 / GAE
│   ├── trainer.py          #   SFT 基座、训练循环、绘图
│   └── _cache/             #   SFT 基座权重（自动生成）
├── ppo/                    # 6.2.4.2  PPO
├── grpo/                   # 6.2.4.3  GRPO
├── dapo/                   # 6.2.4.4  DAPO
├── gspo/                   # 6.2.4.5  GSPO
├── rloo/                   # 6.2.4.6  RLOO / Dr.GRPO
├── reinforce_pp/           # 6.2.4.7  REINFORCE++
├── vine_ppo/               # 6.2.4.8  VinePPO
├── kl_regularized/         # 6.2.4.9  KL 正则化（k1/k2/k3 估计量）
├── dpo/                    # 6.2.4.10 DPO
├── posterior_sampling/     # 6.2.4.11 基于后验采样的推理时缩放
├── rlft/                   # 6.2.4.12 RLFT 作为摊销后验采样
├── 学习路径.md             # 推荐学习顺序与每阶段自检问题
├── compare_all.py          # 一键对比全部算法
└── compare_out/            # 对比图与 summary.json（自动生成）
```

## 从公式到代码：对照表

| 书中公式 | 代码位置 |
|---|---|
| Eq. 6.13–6.18 PPO 目标 | `ppo/ppo.py` |
| Eq. 6.19–6.21 GRPO | `grpo/grpo.py` |
| Eq. 6.22 DAPO 非对称裁剪 | `dapo/dapo.py` |
| Eq. 6.23–6.24 GSPO 序列级比 | `gspo/gspo.py` |
| Eq. 6.25–6.28 RLOO / Dr.GRPO | `rloo/rloo.py` |
| Eq. 6.29–6.31 REINFORCE++ | `reinforce_pp/reinforce_pp.py` |
| Figure 6.1(c) VinePPO | `vine_ppo/vine_ppo.py` |
| Eq. 6.32–6.35 KL 估计量 | `kl_regularized/kl_regularized.py` |
| Eq. 6.36–6.45 DPO | `dpo/dpo.py` |
| Eq. 6.46–6.49 后验采样 | `posterior_sampling/posterior_sampling.py` |
| Eq. 6.50–6.51 RLFT | `rlft/rlft.py` |

## 复现说明与已知局限

1. **这是教学实现，不是生产级 RLHF 框架**。模型、数据、奖励函数都刻意极小，
   目标是让 12 个算法的"损失函数差异"一眼可见，而不是追求 SOTA 准确率。
2. **结果可复现**。所有示例都调用 `common.set_deterministic(seed)`（固定 python/numpy/torch/cuda
   随机源 + `cudnn.deterministic=True` + `use_deterministic_algorithms`）。
   在相同 GPU 上两次完整运行 `compare_all.py`，各项准确率完全一致。
   换 GPU 或换 torch 版本时，浮点归约顺序可能不同，仍可能出现 ±1~2% 的抖动。
3. **PPO 在本任务上偏弱（0.525）**是合理的：稀疏奖励 + 小 GRU 价值网络本身就难拟合，
   而组基线方法（GRPO 系列）恰好规避了这一点，这也正是书中 6.2.4.3 的动机。
4. **KL-GRPO 与 GRPO 几乎持平**：玩具任务的基座已经很接近最优区域，
   beta=0.05 的约束作用不明显；在真实 LLM 上 KL 约束对防止退化更关键。
5. **RLFT 的前向/反向 KL 差异不显著**：两位加法任务太简单，两种方向都能提升准确率；
   书中讨论的"反向 KL 保留多样性、防灾难性遗忘"需要更复杂的任务才能明显观察到。
6. **不同脚本里同一算法的数字会略有不同**：`compare_all.py` 里各算法顺序执行、
   共用同一个随机源状态，而单独跑 `example.py` 时从初始 seed 开始，得到的结果会差 1~3 个百分点
   （例如 DPO 单独跑 200 步得 0.545，对比脚本里 150 步得 0.506）。
   这是随机数消耗顺序不同导致的，不是算法实现差异。
7. **想换成更真实的任务**：把 `common/toy_env.py` 的 `AddTask` 换成任意
   `(prompt_ids, reward_fn)` 的实现即可；`common/model.py` 换成 HuggingFace 模型
   （只需提供 `sequence_logprob(prompt, response)` 和 `sample(...)` 两个接口）。
