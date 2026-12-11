"""DPO（Direct Preference Optimization，Section 6.2.4.10，Eq. 6.36–6.45）。

不必先拟合奖励模型再 RL；DPO 直接从偏好对 (x, y_w, y_l) 优化策略。
推导的核心：KL 正则化 RL 的目标有闭式最优解（Eq. 6.41）

    pi*(y|x) = (1/Z(x)) pi_ref(y|x) exp(R(x,y)/beta)

反解出 R（Eq. 6.42），代入 Bradley-Terry 模型（Eq. 6.43）后 Z(x) 恰好抵消，
得到可直接优化的损失（Eq. 6.45）：

    L = -log sigmoid( beta*[log(pi_theta(y_w|x)/pi_ref(y_w|x))
                          - log(pi_theta(y_l|x)/pi_ref(y_l|x))] )

数据：本任务没有人工偏好对，我们用**可验证奖励构造偏好对**——
同一 prompt 下答对的回答为 y_w、答错的为 y_l（rejection-sampling 构造）。
"""
import torch
import torch.nn.functional as F


def seq_logprob(model, prompt, response, mask, length_normalize=False):
    """返回 (序列 log-prob, 是否做过长度归一化)。"""
    lp = model.sequence_logprob(prompt, response) * mask
    total = lp.sum(-1)
    if length_normalize:
        total = total / mask.sum(-1).clamp(min=1)
    return total


class DPO:
    def __init__(self, policy, ref, task, *, lr=5e-5, beta=0.1, batch=32,
                 temperature=0.9, device="cpu", length_normalize=True):
        self.policy, self.ref, self.task = policy, ref, task
        self.cfg = dict(lr=lr, beta=beta, batch=batch, temperature=temperature,
                        length_normalize=length_normalize)
        self.device = device

    def step(self, opt, step, gen):
        cfg, dev = self.cfg, self.device
        B = cfg["batch"]
        a, b = self.task.sample_pairs(B, gen)
        prompts = self.task.make_prompts(a, b).to(dev)

        # 每个 prompt 采 2 条回答；一正一负才构成一个偏好对
        rep = prompts.repeat_interleave(2, 0)
        resp2, mask2 = self.policy.sample(rep, self.task.max_resp_len,
                                          temperature=cfg["temperature"])
        R = self.task.reward_batch(a.repeat_interleave(2), b.repeat_interleave(2),
                                   resp2.cpu(), mask2.cpu()).to(dev).view(B, 2)
        valid = R[:, 0] != R[:, 1]                     # 只保留有区分度的对
        n_pairs = int(valid.sum())
        if n_pairs == 0:
            # 这条批样本没有可用的偏好对（模型要么全对要么全错），跳过
            return {"loss": torch.tensor(0.0, device=dev), "reward": float(R.mean()),
                    "pairs": 0.0, "pref_acc": 0.5}

        resp = resp2.view(B, 2, -1)[valid]
        mask = mask2.view(B, 2, -1)[valid]
        prompts, R = prompts[valid], R[valid]
        win_is_0 = (R[:, 0] > R[:, 1])
        w = torch.where(win_is_0, 0, 1)                # 胜者索引
        l = 1 - w
        ar = torch.arange(n_pairs, device=dev)
        yw, mw = resp[ar, w], mask[ar, w]
        yl, ml = resp[ar, l], mask[ar, l]

        ln = cfg["length_normalize"]
        lp_w = seq_logprob(self.policy, prompts, yw, mw, ln)
        lp_l = seq_logprob(self.policy, prompts, yl, ml, ln)
        with torch.no_grad():                          # 参考模型不参与求导
            rp_w = seq_logprob(self.ref, prompts, yw, mw, ln)
            rp_l = seq_logprob(self.ref, prompts, yl, ml, ln)

        # Eq. 6.45：隐含奖励 = beta * log(pi_theta/pi_ref)
        logits = cfg["beta"] * ((lp_w - rp_w) - (lp_l - rp_l))
        loss = -F.logsigmoid(logits).mean()
        pref_acc = (logits > 0).float().mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        opt.step()
        # 注意：这里 reward 报的是"本轮采样中胜者（正确回答）的比例上界"，
        # DPO 的奖励来自偏好对，正确率请以 run_training 的 eval acc 为准
        return {"loss": float(loss.detach()), "reward": float(R.mean()),
                "pairs": float(n_pairs), "pref_acc": float(pref_acc)}
