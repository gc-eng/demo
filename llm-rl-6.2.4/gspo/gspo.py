"""GSPO（Group Sequence Policy Optimization，Section 6.2.4.5，Eq. 6.23–6.24）。

GRPO 的缺陷：奖励是序列级的，但重要性比 rho 却逐 token 计算。
GSPO 改成**序列级**似然比（并且带长度归一化，使幅度可比）：

    rho_nj = ( pi_theta(a_j|s_n) / pi_old(a_j|s_n) ) ^ (1/|a_j|)          Eq. 6.24
           = exp( 1/|a_j| * sum_t log pi_theta(a_jt|...) - log pi_old(...) )

    J_GSPO = 1/N sum_n 1/J sum_j min( rho_nj*A_nj, clip(rho_nj)*A_nj )    Eq. 6.23

注意：长度归一化取的是几何平均，等价于对整条序列的 log 概率取平均后再 exp。
"""
import torch


class GSPO:
    def __init__(self, policy, ref, task, *, lr=5e-5, n_group=8, batch=32,
                 clip=0.2, temperature=0.7, device="cpu"):
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, n_group=n_group, batch=batch, clip=clip,
                        temperature=temperature)
        self.device = device

    def step(self, opt, step, gen):
        from common.model import group_rollout
        cfg, dev = self.cfg, self.device
        N, J = cfg["batch"], cfg["n_group"]
        a, b = self.task.sample_pairs(N, gen)
        prompts = self.task.make_prompts(a, b)

        resp, mask, old_lp_token = group_rollout(self.policy, self.task, prompts, J,
                                                 device=dev, temperature=cfg["temperature"])
        R = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(dev)   # [N,J]
        A = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)).detach()

        rep = prompts.repeat_interleave(J, 0).to(dev)
        nlp_token = self.policy.sequence_logprob(rep, resp.view(N * J, -1)).view(N, J, -1)

        # 序列长度 L_j（有效 token 数） -> 长度归一化的序列级 log 比
        L = mask.sum(-1).clamp(min=1)                                   # [N,J]
        log_ratio_seq = ((nlp_token - old_lp_token).sum(-1)) / L        # Eq. 6.24 的 log
        rho = torch.exp(log_ratio_seq)                                  # [N,J] 序列级

        # Eq. 6.23
        obj = torch.min(rho * A, torch.clamp(rho, 1 - cfg["clip"], 1 + cfg["clip"]) * A)
        loss = -obj.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()

        clip_frac = ((rho - 1).abs() > cfg["clip"]).float().mean()
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "rho_mean": float(rho.mean()), "clip_frac": float(clip_frac)}
