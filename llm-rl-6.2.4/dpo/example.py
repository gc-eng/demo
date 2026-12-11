"""DPO 运行示例。

数据没有人工标注，用可验证奖励自动构造偏好对（同一题下答对 vs 答错）。
运行：python example.py
"""
import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import AddTask, clone_frozen, plot_history, run_training, sft_pretrain, set_deterministic
from dpo import DPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_deterministic(args.seed)
    task = AddTask(n_digits=2)
    base = sft_pretrain(task, device=args.device, seed=0)
    policy = copy.deepcopy(base)
    policy.train()
    ref = clone_frozen(base)

    algo = DPO(policy, ref, task, lr=5e-5, beta=args.beta, batch=32,
               temperature=0.9, device=args.device)
    metrics = run_training(
        policy, task, algo.step,
        steps=args.steps, eval_every=20, device=args.device,
        eval_set=task.fixed_eval_set(512),
        out_dir=Path(__file__).parent / "out", algorithm="DPO", lr=5e-5,
        config={"seed": args.seed, **algo.cfg, "task": "add2"},
    )
    plot_history(metrics, Path(__file__).parent / "out" / "curve.png",
                 title=f"DPO（beta={args.beta}）：{metrics['first_acc']:.2f} → {metrics['final_acc']:.2f}")


if __name__ == "__main__":
    main()
