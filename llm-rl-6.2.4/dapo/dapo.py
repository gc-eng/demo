"""DAPO（Section 6.2.4.4，Eq. 6.22）。

相比 GRPO 的四个关键改动（DAPO 论文 Yu et al. 2025）：
1. 非对称裁剪：clip(rho, 1-eps_low, 1+eps_high)，eps_high=0.28 > eps_low=0.2。
   概率被压低（rho < 1）的 token 被常规收紧，而 rho 很大的 token 放宽，
   避免过度压制"新发现的正确路径"，缓解熵崩溃。
2. 动态采样：整组全对或全错的 prompt 没有优势信号，直接丢弃。
3. token 级损失：Eq. 6.21 有个 1/|a_j| 的长度归一化，DAPO 改为全局 token 平均，
   避免长序列被稀释（书中也提到这个长度归一化有争议，见脚注 7）。
4. 过长过滤：超过最大长度仍未 EOS 的回答给 -1 惩罚（本玩具任务里不存在）。
"""
import torch


class DAPO:
    def __init__(self, policy, ref, task, *, lr=5e-5, n_group=8, batch=32,
                 eps_low=0.2, eps_high=0.28, kl_coef=0.0, temperature=0.7,
                 device="cpu", dynamic_sampling=True):
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, n_group=n_group, batch=batch, eps_low=eps_low,
                        eps_high=eps_high, kl_coef=kl_coef, temperature=temperature,
                        dynamic_sampling=dynamic_sampling)
        self.device = device

    def step(self, opt, step, gen):
        from common.model import group_rollout
        cfg, dev = self.cfg, self.device
        N, J = cfg["batch"], cfg["n_group"]
        a, b = self.task.sample_pairs(N, gen)
        prompts = self.task.make_prompts(a, b).to(dev)      # 与 resp/mask 同设备，便于按 keep 掩码

        resp, mask, old_lp = group_rollout(self.policy, self.task, prompts, J,
                                           device=dev, temperature=cfg["temperature"])
        R = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(dev)   # [N,J]

        # ---------- 改动 2：动态采样，丢掉无信号（全对/全错）的组 ----------
        if cfg["dynamic_sampling"]:
            keep = (R.max(1).values - R.min(1).values) > 0
            if keep.any():
                resp, mask, old_lp = resp[keep], mask[keep], old_lp[keep]
                prompts, R, a, b = prompts[keep], R[keep], a[keep.cpu()], b[keep.cpu()]
        n_eff = resp.size(0)
        if n_eff == 0:      # 极端情况：整批都无信号
            return {"loss": torch.tensor(0.0), "reward": float(R.mean()), "skip": 1.0}

        mu = R.mean(1, keepdim=True)
        A = (R - mu).detach()          # DAPO 常用 Dr.GRPO 式基线（不做 std 归一化）

        rep = prompts.repeat_interleave(J, 0).to(dev)
        nlp = self.policy.sequence_logprob(rep, resp.view(n_eff * J, -1)).view(n_eff, J, -1)
        ratio = torch.exp(nlp - old_lp)
        Am = A.unsqueeze(-1).expand_as(ratio)

        # ---------- 改动 1：非对称裁剪（Eq. 6.22）----------
        clipped = torch.clamp(ratio, 1 - cfg["eps_low"], 1 + cfg["eps_high"]) * Am
        obj = torch.min(ratio * Am, clipped)

        # ---------- 改动 3：token 级损失 ----------
        loss = -(obj * mask).sum() / mask.sum().clamp(min=1)

        if cfg["kl_coef"] > 0:
            with torch.no_grad():
                ref_lp = self.ref.sequence_logprob(rep, resp.view(n_eff * J, -1)).view(n_eff, J, -1)
            log_r = nlp - ref_lp
            loss = loss + cfg["kl_coef"] * (((torch.exp(log_r) - 1) - log_r) * mask).sum() / mask.sum().clamp(min=1)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()

        # 裁剪比例：DAPO 放宽上界后的关键观测指标
        upper = ratio > 1 + cfg["eps_high"]
        lower = ratio < 1 - cfg["eps_low"]
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "kept": float(n_eff / N),
                "clip_hi": float((upper * mask).sum() / mask.sum()),
                "clip_lo": float((lower * mask).sum() / mask.sum())}
