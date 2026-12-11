"""VinePPO（Section 6.2.4.8，Eq. 无独立编号，对应 Figure 6.1(b)(c)）。

GRPO 只用一个组内基线，对所有中间状态一视同仁。VinePPO 利用"语言环境可重置"：
把回答前缀重新输入模型，从任意中间状态 s_t 出发再采样 K 条**续写**，
用这些续写的平均回报作为该状态的蒙特卡洛价值估计（Figure 6.1(c)）：

    b_t = V_MC(s_t) = 1/K sum_k R(s_t + eta_k),  eta_k ~ pi(.|s_t)
    A_t = R(s_0 + a) - b_t                      （逐 token 的优势）

代价：每一步都要重新输入前缀并续写 K 次，非常慢。
本实现只在少数几个"检查点"位置做这种 vine 采样，用参数 k_sweep 控制：
k_sweep=1 退化为普通 REINFORCE（b=R 序列常量近似），k_sweep>1 才是真正的 VinePPO。

为保持教学清晰，这里用 **REINFORCE 型损失**（无重要性比）：
    J = sum_t A_t * log pi(a_t|s_t) / |a|
"""
import torch


class VinePPO:
    def __init__(self, policy, ref, task, *, lr=5e-5, n_group=4, batch=16,
                 k_replay=4, checkpoints=(1, 2, 3), temperature=0.7, device="cpu"):
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, n_group=n_group, batch=batch, k_replay=k_replay,
                        checkpoints=list(checkpoints), temperature=temperature)
        self.device = device

    @torch.no_grad()
    def vine_value(self, prompts_plus_prefix, a, b):
        """从给定前缀状态出发，采样 K 条续写，返回平均奖励 [B]。"""
        K = self.cfg["k_replay"]
        B = prompts_plus_prefix.size(0)
        # 前缀已含部分答案；对每个状态复制 K 次再续写
        rep = prompts_plus_prefix.repeat_interleave(K, 0)
        # 续写长度 = 剩余最大长度
        remain = self.task.max_seq_len - rep.size(1)
        if remain <= 0:
            return torch.zeros(B, device=self.device)
        resp, mask = self.policy.sample(rep, remain, temperature=self.cfg["temperature"])
        a_rep = a.repeat_interleave(K)
        b_rep = b.repeat_interleave(K)
        R = self.task.reward_batch(a_rep, b_rep, resp.cpu(), mask.cpu()).to(self.device)
        return R.view(B, K).mean(1)

    def step(self, opt, step, gen):
        cfg, dev = self.cfg, self.device
        B = cfg["batch"]
        a, b = self.task.sample_pairs(B, gen)
        prompts = self.task.make_prompts(a, b).to(dev)

        with torch.no_grad():
            resp, mask = self.policy.sample(prompts, self.task.max_resp_len,
                                            temperature=cfg["temperature"])
            R_final = self.task.reward_batch(a, b, resp.cpu(), mask.cpu()).to(dev)  # [B]
            logp_all = self.policy.state_logprobs(prompts, resp)                    # [B,T,V]

        # ---------- 逐 token 的状态价值（vine 采样）----------
        T = resp.size(1)
        values = torch.zeros(B, T, device=dev)
        for t in range(T):
            # 只对少数检查点做 vine；其余位置沿用最终奖励（近似）
            if (t + 1) not in cfg["checkpoints"]:
                values[:, t] = R_final
                continue
            # 前缀 = prompt + resp[:, :t+1]
            prefix = torch.cat([prompts, resp[:, :t + 1]], dim=1)
            # 从该前缀继续的真实续写价值
            values[:, t] = self.vine_value(prefix, a, b)

        adv = (R_final.unsqueeze(1) - values.detach()) * mask      # A_t

        # ---------- REINFORCE 损失 ----------
        nlp = self.policy.sequence_logprob(prompts, resp)          # [B,T]
        per_seq = (adv * nlp).sum(-1) / mask.sum(-1).clamp(min=1)
        loss = -per_seq.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()

        return {"loss": float(loss.detach()), "reward": float(R_final.mean()),
                "adv_abs_mean": float(adv.abs().sum() / mask.sum().clamp(min=1))}
