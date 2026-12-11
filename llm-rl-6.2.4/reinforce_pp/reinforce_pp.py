"""REINFORCE++（Section 6.2.4.7，Eq. 6.29–6.31）。

RLOO 为每个 prompt 单独估计基线 mu_n，这可能让简单 prompt 被过度优化（奖励欺骗）。
REINFORCE++ 改为在**整个 batch 全局**计算均值和标准差，无偏且更稳：

    变体 A（Eq. 6.29）：全局标准化
        A_nj = (R_nj - mu) / sigma，
        mu, sigma 来自批内所有 N*J 个样本

    变体 B（Eq. 6.30–6.31）：先减组内均值，再做全局标准化
        A~_nj = R_nj - mu_n
        A_nj  = (A~_nj - mu) / sigma，mu, sigma 来自所有 A~

另外，REINFORCE++ 通常不做 PPO 的多轮裁剪（因为单步更新、没有复用 rollout），
也可以加 KL 优势修正。这里两种变体都可切换。
"""
import torch


class ReinforcePlusPlus:
    def __init__(self, policy, ref, task, *, lr=5e-5, n_group=8, batch=32,
                 temperature=0.7, device="cpu", variant="global", use_clip=False,
                 clip=0.2):
        assert variant in ("global", "local_then_global")
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, n_group=n_group, batch=batch, temperature=temperature,
                        variant=variant, use_clip=use_clip, clip=clip)
        self.device = device

    def advantages(self, R):
        """Eq. 6.29 / EQ. 6.30-6.31。R: [N,J] -> A: [N,J]。"""
        if self.cfg["variant"] == "global":
            mu = R.mean()
            sd = R.std()
            return ((R - mu) / (sd + 1e-6)).detach()
        # local_then_global
        A_local = R - R.mean(1, keepdim=True)              # Eq. 6.30
        mu = A_local.mean()
        sd = A_local.std()
        return ((A_local - mu) / (sd + 1e-6)).detach()     # Eq. 6.31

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
        print_adv = float(A.abs().mean())

        rep = prompts.repeat_interleave(J, 0).to(dev)
        nlp = self.policy.sequence_logprob(rep, resp.view(N * J, -1)).view(N, J, -1)
        Am = A.unsqueeze(-1).expand_as(nlp)

        if cfg["use_clip"]:
            ratio = torch.exp(nlp - old_lp)
            obj = torch.min(ratio * Am, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * Am)
        else:
            # 纯 REINFORCE 风格：直接用 pi_theta 的 log 概率（不做重要性修正）
            obj = nlp * Am
        per_seq = (obj * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        loss = -per_seq.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "adv_abs_mean": print_adv}
