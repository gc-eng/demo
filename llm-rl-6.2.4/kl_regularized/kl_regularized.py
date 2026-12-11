"""KL 正则化（Section 6.2.4.9，Eq. 6.32–6.35）。

防止策略偏离基座模型 pi_ref 太远，标准做法是在每个 token 的奖励上加 KL 惩罚：

    R_hat_nt = R_n - beta * D_KL( pi_old(.|s_t) || pi_ref(.|s_t) )        Eq. 6.32

KL 本身无法精确计算（要对整个词表求和），所以用单样本估计量：

    k1 = log r = log q(a) - log p(a)                                      Eq. 6.33  无偏，高方差
    k2 = 1/2 (log r)^2                                                    Eq. 6.34  有偏，低方差
    k3 = (r - 1) - log r                                                  Eq. 6.35  无偏且低方差
        （但 k3 的梯度有偏，Tang 2025 / REINFORCE++ 推荐 k2）

本模块实现三种估计量的对比实验：给定同一个 q、p（两个分布），
直接按上式计算每个 token 的 KL 估计，并统计均值/方差/偏差。
然后在 GRPO 上演示把 KL 惩罚接入训练目标的效果。

运行 `python example.py` 会先打印估计量对比表，再跑一次带 KL 的 GRPO。
"""
import torch
import torch.nn.functional as F


def kl_estimators(logq, logp):
    """logq, logp: [..., V] 两个分布的 log-softmax。

    返回 (k1, k2, k3)，每个都是 [...]（对每个样本一个标量估计）。
    """
    # 从 q 采样一个 token，按该 token 的 log 比计算
    q = logq.exp()
    idx = torch.multinomial(q.reshape(-1, q.size(-1)), 1).view(*logq.shape[:-1], 1)
    log_r = (logq - logp).gather(-1, idx).squeeze(-1)      # log r(a), a~q
    r = log_r.exp()
    k1 = log_r
    k2 = 0.5 * log_r ** 2
    k3 = (r - 1.0) - log_r
    return k1, k2, k3


def approx_kl_k3(logp, logq):
    """按 token 的 k3（Eq. 6.35），可用于训练目标里的 KL 惩罚项。

    logp = log pi_theta(a_t|s_t)（在采样到的 a_t 上）
    logq = log pi_old(a_t|s_t)  或者 pi_ref
    """
    log_r = logp - logq
    return (torch.exp(log_r) - 1.0) - log_r


def exact_kl(logq, logp):
    """全词表精确 KL，用来衡量估计量的偏差（仅玩具任务做得起）。"""
    return (logq.exp() * (logq - logp)).sum(-1)


class GRPOWithKL:
    """带 KL 惩罚项的 GRPO，clip 与 Eq. 6.21 一致，额外加 Eq. 6.32 的 KL 形状惩罚。"""

    def __init__(self, policy, ref, task, *, lr=5e-5, n_group=8, batch=32, clip=0.2,
                 beta=0.05, kl_estimator="k3", temperature=0.7, device="cpu"):
        assert kl_estimator in ("k1", "k2", "k3")
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, n_group=n_group, batch=batch, clip=clip,
                        beta=beta, kl_estimator=kl_estimator, temperature=temperature)
        self.device = device

    def step(self, opt, step, gen):
        from common.model import group_rollout
        cfg, dev = self.cfg, self.device
        N, J = cfg["batch"], cfg["n_group"]
        a, b = self.task.sample_pairs(N, gen)
        prompts = self.task.make_prompts(a, b)

        resp, mask, old_lp = group_rollout(self.policy, self.task, prompts, J,
                                           device=dev, temperature=cfg["temperature"])
        R = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(dev)      # [N,J]
        A = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)).detach()

        rep = prompts.repeat_interleave(J, 0).to(dev)
        nlp = self.policy.sequence_logprob(rep, resp.view(N * J, -1)).view(N, J, -1)
        with torch.no_grad():
            ref_lp = self.ref.sequence_logprob(rep, resp.view(N * J, -1)).view(N, J, -1)

        # Eq. 6.32：把 -beta*KL 加到每个 token 的优势上（等价于在损失里加 KL 项）
        log_r = nlp - ref_lp
        if cfg["kl_estimator"] == "k1":
            kl = log_r
        elif cfg["kl_estimator"] == "k2":
            kl = 0.5 * log_r ** 2
        else:
            kl = (torch.exp(log_r) - 1.0) - log_r

        # 稀疏的序列奖励 A -> 逐 token 优势，再减去 beta*KL（按 token）
        Am = A.unsqueeze(-1).expand_as(nlp) - cfg["beta"] * kl

        ratio = torch.exp(nlp - old_lp)
        obj = torch.min(ratio * Am, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * Am)
        per_seq = (obj * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        loss = -per_seq.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "kl_mean": float(((kl * mask).sum() / mask.sum().clamp(min=1)).detach())}
