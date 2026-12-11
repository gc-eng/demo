"""PPO（Section 6.2.4.2，Eq. 6.13–6.18）。

单轮（上下文老虎机）设定下的 PPO：
    rho_n(theta) = pi_theta(a_n|s_n) / pi_old(a_n|s_n)          Eq. 6.14
    A_n = R_n - b_n                                              Eq. 6.16
    J   = E[ min(rho*A, clip(rho,1-eps,1+eps)*A) ]              Eq. 6.13

与书中"整条回答当作一个动作"的写法略有不同，这里采用 LLM 实践中通行的
**逐 token 重要性比 + GAE**：书中的 A_n 是序列级优势，展开到 token 后就是
每个 token 共享同一个序列回报；为了让评论员能给出中间状态的基线，
我们用逐 token 的 V(st) 和 GAE(λ) 计算优势（与 Eq. 6.18 的 b=V(s+a) 同源）。
"""
import torch

from common.model import ValueCritic, gae_advantages


class PPO:
    def __init__(self, policy, ref, task, *, lr=5e-5, clip=0.2, kl_coef=0.02,
                 gamma=1.0, lam=0.95, ppo_epochs=2, batch=32, hidden=96,
                 temperature=0.7, device="cpu"):
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, clip=clip, kl_coef=kl_coef, gamma=gamma, lam=lam,
                        ppo_epochs=ppo_epochs, batch=batch, temperature=temperature)
        self.device = device
        self.value = ValueCritic(hidden).to(device)
        self.vopt = torch.optim.AdamW(self.value.parameters(), lr=1e-3)

    def _token_rewards(self, R_seq, mask):
        """把序列级奖励放在每条回答的最后一个有效 token 上（Eq. 6.12 稀疏奖励）。"""
        r = torch.zeros_like(mask)
        last = mask.sum(1).long() - 1                      # 每条序列最后一个有效位置
        r[torch.arange(mask.size(0)), last] = R_seq
        return r

    def step(self, opt, step, gen):
        cfg, dev = self.cfg, self.device
        B = cfg["batch"]
        a, b = self.task.sample_pairs(B, gen)
        prompts = self.task.make_prompts(a, b).to(dev)

        with torch.no_grad():
            resp, mask = self.policy.sample(prompts, self.task.max_resp_len,
                                            temperature=cfg["temperature"])
            logp_old = self.policy.sequence_logprob(prompts, resp) * mask
            R = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(dev)   # [B]
            values = self.value(prompts, resp) * mask
            rewards = self._token_rewards(R, mask)
            adv = gae_advantages(rewards, values, mask, cfg["gamma"], cfg["lam"])
            # 优势标准化：PPO 的常规做法，让学习率对奖励尺度不敏感
            adv = (adv - adv[mask > 0].mean()) / (adv[mask > 0].std() + 1e-8)
            adv = adv * mask
            returns = adv + values                               # 价值网络回归目标

        # 固定一批 rollout，做多个 PPO epoch（同策略多步复用，这是 PPO 的核心）
        for _ in range(cfg["ppo_epochs"]):
            # ---- value ----
            v = self.value(prompts, resp)
            v_loss = (((v - returns) ** 2) * mask).sum() / mask.sum()
            self.vopt.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
            self.vopt.step()

            # ---- policy ----
            logp = self.policy.sequence_logprob(prompts, resp) * mask
            with torch.no_grad():
                logp_ref = self.ref.sequence_logprob(prompts, resp) * mask
            ratio = torch.exp(logp - logp_old)                   # Eq. 6.14（逐 token）
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv
            pg = -torch.min(unclipped, clipped)

            # KL(pi_theta || pi_ref) 的 k3 估计（Eq. 6.35），加在奖励上等价于加在损失里
            log_r = logp - logp_ref
            kl = ((torch.exp(log_r) - 1) - log_r) * mask

            denom = mask.sum().clamp(min=1)
            loss = (pg.sum() + cfg["kl_coef"] * kl.sum()) / denom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            opt.step()

        clip_frac = ((ratio - 1).abs() > cfg["clip"]).float().mul(mask).sum() / denom
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "entropy": float((-(torch.exp(logp.detach()) * logp.detach() * mask).sum() / denom)),
                "clip_frac": float(clip_frac), "value_loss": float(v_loss)}
