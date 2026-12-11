"""共享的训练基础设施：SFT 基座（只训练一次并缓存）、训练循环、绘图设置。"""
from pathlib import Path

import torch
from torch import nn

from .model import TinyPolicy, eval_accuracy, save_run
from .toy_env import AddTask

CACHE = Path(__file__).resolve().parent / "_cache"


def sft_pretrain(task: AddTask, *, steps=600, batch=256, lr=3e-3,
                 device="cpu", seed=0, hidden=96, force=False) -> TinyPolicy:
    """最大似然预训练（模拟 SFT 后的基座模型 π_ref）。

    所有算法用同一个缓存基座，结果才可横向比较。
    """
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"sft_d{task.n_digits}_h{hidden}_s{seed}_st{steps}.pt"
    model = TinyPolicy(hidden).to(device)
    if path.exists() and not force:
        model.load_state_dict(torch.load(path, map_location=device))
        return model

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        a, b = task.sample_pairs(batch, g)
        p = task.make_prompts(a, b).to(device)
        ans = torch.tensor([task.encode_answer(int(x), int(y)) for x, y in zip(a, b)], device=device)
        msk = torch.tensor([task.answer_mask(int(x), int(y)) for x, y in zip(a, b)], device=device)
        lp = model.sequence_logprob(p, ans)
        loss = -(lp * msk).sum(-1).div(msk.sum(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.save(model.state_dict(), path)
    return model


def run_training(model, task, step_fn, *, steps, eval_every, device, eval_set,
                 out_dir, algorithm, lr, config, extra_modules=None):
    """训练循环。

    step_fn(optimizer, step, gen) -> {"loss": Tensor, "reward": float, ...}
    model 的优化器由本函数创建；如需额外的网络（如 PPO 的 value），
    在 step_fn 内部自行建优化器，或通过 extra_modules 传入。
    """
    import time
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(config.get("seed", 0))
    hist = {"step": [], "acc": [], "train_reward": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        info = step_fn(opt, step, gen)
        if step == 1 or step == steps or step % eval_every == 0:
            acc = eval_accuracy(model, task, eval_set, device)
            hist["step"].append(step)
            hist["acc"].append(round(acc, 4))
            hist["train_reward"].append(round(float(info["reward"]), 4))
            print(f"step {step:4d}/{steps} | eval acc {acc:.3f} | "
                  f"train reward {info['reward']:.3f} | {time.time() - t0:5.1f}s")
    metrics = {
        "algorithm": algorithm,
        "history": hist,
        "final_acc": hist["acc"][-1],
        "first_acc": hist["acc"][0],
        "train_seconds": round(time.time() - t0, 1),
    }
    metrics.update({k: v for k, v in info.items() if k != "loss" and isinstance(v, (int, float))})
    save_run(model, out_dir, algorithm=algorithm, metrics=metrics, config=config)
    return metrics


def plot_history(metrics, out_path, *, title, extra=None):
    """画训练曲线：准确率 + 训练奖励。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 170      # 中文小字号在低 dpi 下会糊成一团

    h = metrics["history"]
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.plot(h["step"], h["acc"], "o-", color="#2563eb", lw=1.8, ms=4, label="贪心解码准确率")
    ax1.set_xlabel("训练步数", fontsize=10)
    ax1.set_ylabel("评测准确率", color="#2563eb", fontsize=10)
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(h["step"], h["train_reward"], "s--", color="#ea580c", lw=1.3, ms=3, label="训练采样奖励")
    ax2.set_ylabel("训练批平均奖励", color="#ea580c", fontsize=10)
    ax2.tick_params(axis="y", labelcolor="#ea580c")
    ax2.set_ylim(0, 1)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=9, framealpha=0.9)
    ax1.set_title(title, fontsize=11, pad=10)
    if extra:
        fig.text(0.98, 0.02, extra, ha="right", fontsize=7, color="#666")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print(f"图已保存到 {out_path}")
