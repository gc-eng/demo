"""玩具语言环境：单轮 MDP（对应书中 Section 6.2.4.1 的问题设定）。

任务：给定加法题 "12+34="，让模型生成答案 "46<eos>"。
    状态 s_t = 提示 + 已生成的 token（书中的 Eq. 6.10，确定性转移）
    动作 a_t = 下一个 token
    奖励：只在 EOS 处给出（Eq. 6.12），R = 1 当且仅当答案完全正确
          → 稀疏的 "可验证奖励"，和数学/代码 RLFT 的设定一致

词表只有 15 个 token，模型很小，所以 12 个算法都能在单卡上几十秒跑完。
"""

from dataclasses import dataclass

import torch

# ---------------- 词表 ----------------
PAD, EOS, BOS = 0, 1, 2          # 填充 / 结束 / 起始
DIGIT0 = 3                       # '0'..'9' -> 3..12
PLUS, EQ = 13, 14                # '+' / '='
VOCAB_SIZE = 15

_TOKEN_CHARS = {
    PAD: "<pad>", EOS: "<eos>", BOS: "<bos>",
    PLUS: "+", EQ: "=",
    **{DIGIT0 + d: str(d) for d in range(10)},
}
_CHAR_TO_ID = {v: k for k, v in _TOKEN_CHARS.items()}


def decode_ids(ids) -> str:
    return "".join(_TOKEN_CHARS[int(i)] for i in ids if int(i) != PAD)


def decode_response(ids) -> str:
    """只解码答案部分，遇到 <eos>/<pad> 停止（答案 = 动作序列 a）。"""
    out = []
    for i in ids:
        i = int(i)
        if i in (EOS, PAD):
            break
        out.append(_TOKEN_CHARS[i])
    return "".join(out)


@dataclass
class AddTask:
    """k 位数 + k 位数加法。n_digits=2 时题目空间 8100 道，足够采样。"""

    n_digits: int = 2

    def __post_init__(self):
        # 提示 = <bos> + 两个 k 位数 + '+' + '='  -> 1 + 2k + 2
        self.prompt_len = 1 + self.n_digits * 2 + 2
        self.max_resp_len = self.n_digits + 2                # 结果最多 k+1 位 + <eos>
        self.max_seq_len = self.prompt_len + self.max_resp_len
        self.lo, self.hi = 10 ** (self.n_digits - 1), 10 ** self.n_digits - 1

    # ---- 编码 ----
    def encode_prompt(self, a: int, b: int):
        sa, sb = str(a).zfill(self.n_digits), str(b).zfill(self.n_digits)
        return [BOS] + [_CHAR_TO_ID[c] for c in f"{sa}+{sb}="]

    def encode_answer(self, a: int, b: int, pad: bool = True):
        ids = [_CHAR_TO_ID[c] for c in str(a + b)] + [EOS]
        if pad:
            ids += [PAD] * (self.max_resp_len - len(ids))
        return ids

    def answer_mask(self, a: int, b: int) -> list:
        n = len(str(a + b)) + 1
        return [1.0] * n + [0.0] * (self.max_resp_len - n)

    # ---- 采样 ----
    def sample_pairs(self, n: int, gen: torch.Generator):
        a = torch.randint(self.lo, self.hi + 1, (n,), generator=gen)
        b = torch.randint(self.lo, self.hi + 1, (n,), generator=gen)
        return a, b

    def make_prompts(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        rows = [self.encode_prompt(int(x), int(y)) for x, y in zip(a, b)]
        return torch.tensor(rows, dtype=torch.long)

    def sample_prompts(self, n: int, gen: torch.Generator):
        """返回 (prompt_ids [n,P], a, b)。"""
        a, b = self.sample_pairs(n, gen)
        return self.make_prompts(a, b), a, b

    def fixed_eval_set(self, n: int = 512, seed: int = 12345):
        """固定评测集：所有算法用同一批题，准确率可直接横向对比。"""
        g = torch.Generator().manual_seed(seed)
        a, b = self.sample_pairs(n, g)
        return self.make_prompts(a, b), a, b

    # ---- 奖励（Eq. 6.12）----
    def reward_batch(self, a, b, resp, mask) -> torch.Tensor:
        """resp [N,J,R], mask [N,J,R] -> 奖励 [N,J]。答案完全正确为 1，否则 0。

        也接受二维输入 [N,R] / [N,R]（无分组，J=1）。
        """
        squeeze = resp.dim() == 2
        if squeeze:
            resp, mask = resp.unsqueeze(1), mask.unsqueeze(1)
        out = torch.zeros(resp.shape[0], resp.shape[1])
        for n in range(resp.shape[0]):
            tgt = str(int(a[n]) + int(b[n]))
            for j in range(resp.shape[1]):
                ids = resp[n, j][mask[n, j] > 0].tolist()
                out[n, j] = 1.0 if decode_response(ids) == tgt else 0.0
        return out.squeeze(1) if squeeze else out
