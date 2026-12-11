"""推理时后验采样（Section 6.2.4.11，Eq. 6.46–6.49）。

把"生成最大化奖励的样本"看成从倾斜后验分布采样：

    p(y|x, O=1) ∝ pi_ref(y|x) * p(O=1|x,y) = (1/Z_x) exp(R(x,y)/beta) pi_ref(y|x)   Eq. 6.46

这是 KL 正则 RL 目标（Eq. 6.48）的最优解（Eq. 6.47）。参数 beta 控制"温度"：
beta 小 -> 更集中到高奖励；beta=1 且 R=log pi_ref^(alpha-1) 时得到幂分布 pi_ref^alpha（Eq. 6.49）。

本文件实现三种免训练的后验采样方法（只在推理时用更多算力，不需要梯度）：
    1. best-of-N：采 N 条，按奖励挑最好（拒绝采样的软版本）
    2. 加权采样（self-consistency 权重）：按 exp(R/beta) 加权多数投票
    3. 温度/幂分布采样：直接用 pi_ref^alpha（Eq. 6.49 的特例）采样

对比指标：准确率 vs 采样次数 N（test-time compute 的缩放曲线）。
"""
import torch


class PosteriorSampler:
    def __init__(self, policy, task, *, beta=0.5, device="cpu"):
        self.policy, self.task = policy, task
        self.beta = beta
        self.device = device

    @torch.no_grad()
    def best_of_n(self, prompts, a, b, n, temperature=1.0):
        """采 N 条，取奖励最高的一条（Eq. 6.46 的 argmax，即 beta->0 的极限）。"""
        rep = prompts.repeat_interleave(n, 0)
        resp, mask = self.policy.sample(rep, self.task.max_resp_len,
                                        temperature=temperature)
        R = self.task.reward_batch(a.repeat_interleave(n), b.repeat_interleave(n),
                                   resp.cpu(), mask.cpu()).to(self.device)
        return float(R.view(-1, n).max(1).values.mean())

    @torch.no_grad()
    def weighted_vote(self, prompts, a, b, n, temperature=1.0):
        """按 exp(R/beta) 加权：等价于从后验做重要性加权（软拒绝采样）。

        对可验证奖励（0/1），权重退化为"正确回答的条数占比"，等价于多数投票。
        这里保留一般形式，方便替换成连续奖励。
        """
        rep = prompts.repeat_interleave(n, 0)
        resp, mask = self.policy.sample(rep, self.task.max_resp_len,
                                        temperature=temperature)
        R = self.task.reward_batch(a.repeat_interleave(n), b.repeat_interleave(n),
                                   resp.cpu(), mask.cpu()).to(self.device)
        w = torch.exp(R / self.beta)
        w = w.view(-1, n)
        # 选择权重累积中位数对应的样本（后验采样的离散近似）
        idx = torch.multinomial(w / w.sum(1, keepdim=True), 1).squeeze(1)
        return R.view(-1, n)[torch.arange(len(idx)), idx].mean()

    @torch.no_grad()
    def tempered(self, prompts, a, b, alpha):
        """从 pi_ref^alpha 采样（Eq. 6.49 的特例）。alpha<1 更平，>1 更尖。

        alpha=1 即原策略；通过 logits/alpha 实现（温度 = 1/alpha）。
        """
        T = 1.0 / max(alpha, 1e-6)
        resp, mask = self.policy.sample(prompts, self.task.max_resp_len, temperature=T)
        R = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(self.device)
        return float(R.mean())


@torch.no_grad()
def scaling_curve(policy, task, eval_set, ns=(1, 2, 4, 8, 16, 32), device="cpu"):
    """准确率随采样次数 N 的缩放曲线（每条题采 N 条取最优）。"""
    sampler = PosteriorSampler(policy, task, device=device)
    prompts, a, b = eval_set
    prompts = prompts.to(device)
    curve = {}
    for n in ns:
        curve[n] = float(sampler.best_of_n(prompts, a, b, n))
        print(f"N={n:3d} | best-of-N acc {curve[n]:.3f}")
    return curve
