"""GRPO（Group Relative Policy Optimization，Section 6.2.4.3，Eq. 6.19–6.21）。

核心：去掉价值网络（评论员），用同一 prompt 下 J 条回答的组内统计量当基线：
    A_hat_nj = (R_nj - mean(R_n)) / std(R_n)              Eq. 6.19
    rho_njt  = pi_theta(a_t|s_t) / pi_old(a_t|s_t)         Eq. 6.20（逐 token）
    J_GRPO   = 1/N sum_n 1/J sum_j 1/|a_j| sum_t min(rho*A, clip(rho)*A)  Eq. 6.21
"""
import torch


class GRPO:
    def __init__(self, policy, ref, task, *, lr=5e-5, n_group=8, batch=32, clip=0.2,
                 kl_coef=0.01, temperature=0.7, device="cpu", std_normalize=True):
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, n_group=n_group, batch=batch, clip=clip,
                        kl_coef=kl_coef, temperature=temperature,
                        std_normalize=std_normalize)
        self.device = device

    def advantages(self, R):
        """Eq. 6.19。std_normalize=False 即 Dr.GRPO（Eq. 6.25），见 rloo 目录的说明。"""
        mu = R.mean(1, keepdim=True)
        if not self.cfg["std_normalize"]:
            return (R - mu).detach()
        sd = R.std(1, keepdim=True)
        return ((R - mu) / (sd + 1e-4)).detach()

    def step(self, opt, step, gen):
        from common.model import group_rollout
        cfg, dev = self.cfg, self.device
        N, J = cfg["batch"], cfg["n_group"]
        a, b = self.task.sample_pairs(N, gen)
        prompts = self.task.make_prompts(a, b)

        # ---------- 采样（旧策略 pi_old）----------
        resp, mask, old_lp = group_rollout(self.policy, self.task, prompts, J,
                                           device=dev, temperature=cfg["temperature"])
        R = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(dev)   # [N,J]
        A = self.advantages(R)                                              # [N,J]

        # ---------- 目标 ----------
        rep = prompts.repeat_interleave(J, 0).to(dev)                       # [N*J,P]
        nlp = self.policy.sequence_logprob(rep, resp.view(N * J, -1)).view(N, J, -1)
        if cfg["kl_coef"] > 0:
            with torch.no_grad():
                ref_lp = self.ref.sequence_logprob(rep, resp.view(N * J, -1)).view(N, J, -1)
        ratio = torch.exp(nlp - old_lp)                                     # Eq. 6.20
        Am = A.unsqueeze(-1).expand_as(ratio)
        obj = torch.min(ratio * Am,
                        torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * Am)

        # Eq. 6.21：按序列长度归一化，长序列不主导损失
        per_seq = (obj * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        loss = -per_seq.mean()

        if cfg["kl_coef"] > 0:
            # KL 的 k3 估计（Eq. 6.35），无偏且低方差
            log_r = nlp - ref_lp
            kl = ((torch.exp(log_r) - 1) - log_r) * mask
            loss = loss + cfg["kl_coef"] * kl.sum() / mask.sum().clamp(min=1)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()

        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "ratio_mean": float((ratio * mask).sum() / mask.sum().clamp(min=1))}
