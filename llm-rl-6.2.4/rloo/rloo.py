"""RLOO 与 Dr.GRPO（Section 6.2.4.6，Eq. 6.25–6.28）。

书中指出 GRPO 的 /std 归一化带来"难度偏差"：极难/极易的 prompt 组内 std 很小，
除以小 std 会让梯度爆炸。两种修法：

Dr.GRPO（Eq. 6.25）：直接去掉分母
    A_nj = R_nj - mean(R_n)

RLOO（Eq. 6.26）：留一法基线，用"除自己之外"的平均奖励
    A_nj = R_nj - mean_{i != j}(R_ni)
    mean_{i!=j} = (sum(R_n) - R_nj) / (J-1)

书中 Eq. 6.27-6.28 证明两者只差一个 J/(J-1) 的缩放因子：
    J/(J-1) * A_DrGRPO = A_RLOO
所以优化方向上等价，梯度尺度略有差别。下面两个实现都给出，方便直接验证。
"""
import torch


class RLOO:
    def __init__(self, policy, ref, task, *, lr=5e-5, n_group=8, batch=32,
                 clip=0.2, temperature=0.7, device="cpu", mode="rloo"):
        assert mode in ("rloo", "dr_grpo")
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, n_group=n_group, batch=batch, clip=clip,
                        temperature=temperature, mode=mode)
        self.device = device

    def advantages(self, R):
        """Eq. 6.26（RLOO）或 Eq. 6.25（Dr.GRPO）。"""
        J = R.size(1)
        if self.cfg["mode"] == "dr_grpo":
            return (R - R.mean(1, keepdim=True)).detach()
        # RLOO：留一法
        total = R.sum(1, keepdim=True)
        leave_one_out = (total - R) / (J - 1)
        return (R - leave_one_out).detach()

    def step(self, opt, step, gen):
        from common.model import group_rollout
        cfg, dev = self.cfg, self.device
        N, J = cfg["batch"], cfg["n_group"]
        a, b = self.task.sample_pairs(N, gen)
        prompts = self.task.make_prompts(a, b)

        resp, mask, old_lp = group_rollout(self.policy, self.task, prompts, J,
                                           device=dev, temperature=cfg["temperature"])
        R = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(dev)
        A = self.advantages(R)

        rep = prompts.repeat_interleave(J, 0).to(dev)
        nlp = self.policy.sequence_logprob(rep, resp.view(N * J, -1)).view(N, J, -1)

        # REINFORCE（无重要性比，单步更新）也可以；这里保留 PPO 式的裁剪比，
        # 这样也更稳，并便于与 GRPO 对比。
        ratio = torch.exp(nlp - old_lp)
        Am = A.unsqueeze(-1).expand_as(ratio)
        obj = torch.min(ratio * Am, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * Am)
        per_seq = (obj * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        loss = -per_seq.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "adv_abs_mean": float(A.abs().mean())}
