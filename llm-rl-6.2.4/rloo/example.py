"""RLOO / Dr.GRPO（留一法基线） 运行示例。

用法：python example.py [--device cpu] [--steps 150]
"""
import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import AddTask, clone_frozen, plot_history, run_training, sft_pretrain, set_deterministic
from rloo import RLOO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--mode", default="rloo", choices=["rloo", "dr_grpo"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    set_deterministic(args.seed)
    task = AddTask(n_digits=2)
    base = sft_pretrain(task, device=args.device, seed=0)
    policy = copy.deepcopy(base)
    policy.train()
    ref = clone_frozen(base)

    algo = RLOO(policy, ref, task, lr=5e-5, n_group=8, device=args.device,
               mode=args.mode)
    metrics = run_training(
        policy, task, algo.step,
        steps=args.steps, eval_every=15, device=args.device,
        eval_set=task.fixed_eval_set(512),
        out_dir=Path(__file__).parent / args.out, algorithm="RLOO", lr=5e-5,
        config={"seed": args.seed, **algo.cfg, "task": "add2"},
    )
    plot_history(metrics, Path(__file__).parent / args.out / "curve.png",
                 title=f"RLOO / Dr.GRPO（留一法基线）：{metrics['first_acc']:.2f} → {metrics['final_acc']:.2f}")


if __name__ == "__main__":
    main()
