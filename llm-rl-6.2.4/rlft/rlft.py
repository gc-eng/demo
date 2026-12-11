"""RLFT 作为摊销后验采样（Section 6.2.4.12，Eq. 6.50–6.51）。

推理时后验采样（best-of-N）很慢；RLFT 通过微调把这份"决策时计算"摊销进权重。
做法是最小化 pi_theta 与倾斜后验 pi* 的 KL（Eq. 6.50），展开后等价于最大化 ELBO，
也即书中 Eq. 6.36 的 KL 正则 RL 目标（Eq. 6.51）：

    J'(theta) = E_{y~pi_theta}[R(y)] - beta * D_KL(pi_theta(·|x) || pi_ref(·|x))

这里用 REINFORCE + 逐 token KL 惩罚实现（对可验证 0/1 奖励，用组内基线降方差）：

    loss = - E[ log pi_theta(y|x) * A ] + beta * E[ KL(pi_theta || pi_ref) ]
    A = R - mean_group(R)                （RLOO 式基线，Eq. 6.26）

对比两个方向：
  * 前向 KL(pi_theta || pi*)  —— RLFT/DPO 的目标，mode-seeking，准确率更高
  * 反向 KL(pi* || pi_theta)  —— mode-covering，保留多样性、防灾难性遗忘

反向 KL 没有可采样闭式，这里用重要性加权近似：
    D_KL(pi* || pi_theta) ≈ E_{y~pi_theta}[ w(y) * (log pi* - log pi_theta) ]
    w ∝ exp(R/beta) 为倾斜后验相对 pi_theta 的权重。
"""
import torch


class RLFT:
    def __init__(self, policy, ref, task, *, lr=5e-5, batch=32, n_group=4, beta=0.1,
                 temperature=0.8, direction="forward", device="cpu"):
        assert direction in ("forward", "reverse")
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, batch=batch, n_group=n_group, beta=beta,
                        temperature=temperature, direction=direction)
        self.device = device

    def step(self, opt, step, gen):
        cfg, dev = self.cfg, self.device
        B, K = cfg["batch"], cfg["n_group"]
        a, b = self.task.sample_pairs(B, gen)
        prompts = self.task.make_prompts(a, b).to(dev)
        rep = prompts.repeat_interleave(K, 0)                      # [B*K, P]

        with torch.no_grad():
            resp, mask = self.policy.sample(rep, self.task.max_resp_len,
                                            temperature=cfg["temperature"])
            R = self.task.reward_batch(a.repeat_interleave(K), b.repeat_interleave(K),
                                       resp.cpu(), mask.cpu()).to(dev).view(B, K)
        mask = mask.view(B, K, -1)
        nlp = self.policy.sequence_logprob(rep, resp).view(B, K, -1)      # [B,K,T]
        with torch.no_grad():
            ref_lp = self.ref.sequence_logprob(rep, resp).view(B, K, -1)

        # 组内基线（Eq. 6.26 的 RLOO 形式），降低梯度方差
        total = R.sum(1, keepdim=True)
        A = (R - (total - R) / (K - 1)).detach()                    # [B,K]

        log_r = nlp - ref_lp                                        # log pi_theta / pi_ref
        kl_tok = (torch.exp(log_r) - 1.0) - log_r                   # k3，Eq. 6.35，逐 token

        per_seq = (nlp * mask).sum(-1) / mask.sum(-1).clamp(min=1)    # 平均逐 token log p
        kl_seq = (kl_tok * mask).sum(-1) / mask.sum(-1).clamp(min=1)  # 平均逐 token KL

        if cfg["direction"] == "forward":
            # 前向 KL：pi_theta 自己采样、自己更新（mode-seeking）
            pg = -(A * per_seq).mean() + cfg["beta"] * kl_seq.mean()
        else:
            # 反向 KL：用后验权重 w(pi*) 给样本重新加权（mode-covering）
            with torch.no_grad():
                w = torch.exp(R / cfg["beta"])
                w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
            # 近似 D_KL(pi* || pi_theta) ∝ E_pi_theta[ w * (log pi* - log pi_theta) ]
            # 由 log pi* = log pi_ref + R/beta - log Z 得
            log_pi_star = ref_lp.detach() + (R / cfg["beta"]).unsqueeze(-1)
            rev_kl = ((w.unsqueeze(-1) * (log_pi_star - nlp)) * mask).sum(-1) / mask.sum(-1).clamp(min=1)
            pg = cfg["beta"] * rev_kl.mean()

        loss = pg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "kl": float(kl_seq.detach().mean())}


@torch.no_grad()
def diversity(policy, task, eval_set, temperature=1.0, n=8, device="cpu"):
    """多样性：同一 prompt 的 n 条采样回答中，不同答案的比例（期望值）。"""
    from common.toy_env import decode_response
    prompts = eval_set[0].to(device)
    rep = prompts.repeat_interleave(n, 0)
    resp, mask = policy.sample(rep, task.max_resp_len, temperature=temperature)
    uniq = []
    for i in range(prompts.size(0)):
        answers = {decode_response(resp[i * n + j][mask[i * n + j] > 0].cpu().tolist())
                   for j in range(n)}
        uniq.append(len(answers) / n)
    return float(sum(uniq) / len(uniq))
