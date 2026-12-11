"""字符级策略模型、采样、评估——所有算法共享，只依赖 torch。

状态定义见书中 Eq. 6.10：
    s_t = 提示 token + 已生成 token 的拼接（确定性转移）
策略见 Eq. 6.9：
    pi(a|s) = prod_t pi(a_t | s_t)
"""
from pathlib import Path
import copy
import json

import torch
from torch import nn

from .toy_env import EOS, PAD, VOCAB_SIZE, decode_response


class TinyPolicy(nn.Module):
    """小型 GRU 语言模型。96 维隐藏层，参数约 2.8 万。"""

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, VOCAB_SIZE)
        self.config = {"hidden": hidden, "vocab_size": VOCAB_SIZE}

    def forward(self, ids):
        h, _ = self.gru(self.emb(ids))
        return self.head(h)                                    # logits [B,L,V]

    def sequence_logprob(self, prompt, response, keep_grad=True):
        """log pi(response | prompt)，返回 [B, T]。

        用 teacher forcing 一次前向：x = [prompt, response[:-1]]，
        取最后 T 个位置的 logits 与 response 对齐（Eq. 6.9 的逐 token 乘积取对数）。
        """
        x = torch.cat([prompt, response[:, :-1]], dim=1)
        logits = self(x)[:, -response.shape[1]:]
        lp = torch.log_softmax(logits, -1)
        out = lp.gather(-1, response.unsqueeze(-1)).squeeze(-1)
        return out if keep_grad else out.detach()

    def state_logprobs(self, prompt, response):
        """整段序列在每个位置的 log-softmax，用于手算熵 / 触发掩码等。"""
        x = torch.cat([prompt, response[:, :-1]], dim=1)
        return torch.log_softmax(self(x)[:, -response.shape[1]:], -1)

    @torch.no_grad()
    def sample(self, prompt, max_new_tokens, *, temperature=1.0, greedy=False):
        """自回归采样。返回 response [B,T] 与有效 token mask [B,T]。"""
        ids = prompt
        out, mask = [], []
        alive = torch.ones(prompt.size(0), dtype=torch.bool, device=prompt.device)
        for _ in range(max_new_tokens):
            logits = self(ids)[:, -1] / max(temperature, 1e-6)
            nxt = logits.argmax(-1) if greedy else logits.softmax(-1).multinomial(1).squeeze(-1)
            out.append(torch.where(alive, nxt, torch.full_like(nxt, PAD)))
            mask.append(alive.float())
            nxt = out[-1]
            alive &= nxt.ne(EOS)
            ids = torch.cat([ids, nxt[:, None]], 1)
        return torch.stack(out, 1), torch.stack(mask, 1)


class ValueCritic(nn.Module):
    """逐 token 状态价值 V(st)，PPO 的评论员（书中 Eq. 6.18 的 b）。"""

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, prompt, response):
        x = torch.cat([prompt, response[:, :-1]], dim=1)
        h, _ = self.gru(self.emb(x))
        return self.head(h[:, -response.shape[1]:]).squeeze(-1)


# ---------------- 优势 / 回报工具 ----------------
def gae_advantages(rewards, values, mask, gamma=1.0, lam=0.95):
    """逐 token GAE(λ)。奖励只在 EOS 位置非零（Eq. 6.12）。"""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    lastgaelam = torch.zeros(B, device=rewards.device)
    nextvalue = torch.zeros(B, device=rewards.device)
    for t in reversed(range(T)):
        m = mask[:, t]
        delta = rewards[:, t] + gamma * nextvalue * m - values[:, t]
        lastgaelam = (delta + gamma * lam * lastgaelam * m) * m
        adv[:, t] = lastgaelam
        nextvalue = values[:, t]
    return adv


# ---------------- 组采样（GRPO 系列）----------------
@torch.no_grad()
def group_rollout(model, task, prompts, n_group, *, device="cpu", temperature=0.7):
    """每个 prompt 采 J 条回答。

    返回
        resp [N, J, T], mask [N, J, T], logp_old [N, J, T]
    其中 logp_old 是旧策略 pi_old 下的逐 token log-prob，用于 Eq. 6.20 的重要性比。
    """
    prompts = prompts.to(device)
    N = prompts.size(0)
    rep = prompts.repeat_interleave(n_group, 0)
    resp, mask = model.sample(rep, task.max_resp_len, temperature=temperature)
    logp = model.sequence_logprob(rep, resp) * mask
    return (resp.view(N, n_group, -1), mask.view(N, n_group, -1),
            logp.view(N, n_group, -1))


# ---------------- 评估 / 保存 ----------------
@torch.no_grad()
def eval_accuracy(model, task, eval_set, device="cpu"):
    prompts, a, b = eval_set
    resp, mask = model.sample(prompts.to(device), task.max_resp_len, greedy=True)
    good = 0
    for i in range(prompts.size(0)):
        ids = resp[i][mask[i] > 0].cpu().tolist()
        good += decode_response(ids) == str(int(a[i]) + int(b[i]))
    return good / prompts.size(0)


def clone_frozen(model):
    """pi_ref：冻结的参考模型（Eq. 6.32 的 pi_ref）。"""
    ref = copy.deepcopy(model)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    return ref


def save_run(model, out_dir, *, algorithm, metrics, config):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "final_model.pt")
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{algorithm}] 权重与指标已保存到 {out}/")


def set_deterministic(seed: int = 0):
    """固定所有随机源，使同一 seed 下的结果可复现。"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
