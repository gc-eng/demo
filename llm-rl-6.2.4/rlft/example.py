"""RLFT 示例：对比前向 KL（mode-seeking）与反向 KL（mode-covering），并观察多样性。

运行：python example.py
"""
import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import AddTask, clone_frozen, run_training, sft_pretrain, set_deterministic
from rlft import RLFT, diversity


def train_one(task, base, direction, device, steps, seed):
    torch.manual_seed(seed)
    policy = copy.deepcopy(base)
    policy.train()
    ref = clone_frozen(base)
    algo = RLFT(policy, ref, task, lr=5e-5, beta=0.1, n_group=4,
                direction=direction, device=device)
    metrics = run_training(
        policy, task, algo.step, steps=steps, eval_every=25, device=device,
        eval_set=task.fixed_eval_set(512),
        out_dir=Path(__file__).parent / "out" / direction,
        algorithm=f"RLFT-{direction}", lr=5e-5,
        config={"seed": seed, **algo.cfg, "task": "add2"},
    )
    return policy, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["figure.dpi"] = 170
    plt.rcParams["axes.unicode_minus"] = False

    task = AddTask(n_digits=2)
    base = sft_pretrain(task, device=args.device, seed=0)
    eval_set = task.fixed_eval_set(256)
    base_div = diversity(base, task, eval_set, device=args.device)
    print(f"基座多样性 {base_div:.3f}")

    results = {}
    for direction in ("forward", "reverse"):
        policy, m = train_one(task, base, direction, args.device, args.steps, args.seed)
        div = diversity(policy, task, eval_set, device=args.device)
        results[direction] = dict(acc=m["final_acc"], div=div, history=m["history"])
        print(f"{direction:8s}: 准确率 {m['final_acc']:.3f} | 多样性 {div:.3f}")

    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for direction, color in (("forward", "#2563eb"), ("reverse", "#16a34a")):
        h = results[direction]["history"]
        ax.plot(h["step"], h["acc"], "o-", color=color, label=f"{direction} KL")
    ax.set_xlabel("训练步数")
    ax.set_ylabel("准确率")
    ax.set_title("RLFT：前向 KL vs 反向 KL（摊销后验采样）", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "compare.png", dpi=170)
    print(f"图已保存到 {out}/compare.png")


if __name__ == "__main__":
    main()
