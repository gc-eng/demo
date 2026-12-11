"""PPO 运行示例。

用法：
    python example.py                     # 默认 GPU，约 20~40 秒
    python example.py --device cpu --steps 100
"""
import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import AddTask, clone_frozen, plot_history, run_training, sft_pretrain, set_deterministic
from ppo import PPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    set_deterministic(args.seed)
    task = AddTask(n_digits=2)
    base = sft_pretrain(task, device=args.device, seed=0)      # 共享缓存基座
    policy = copy.deepcopy(base)
    policy.train()
    ref = clone_frozen(base)

    algo = PPO(policy, ref, task, lr=5e-5, kl_coef=0.02, device=args.device)
    metrics = run_training(
        policy, task, algo.step,
        steps=args.steps, eval_every=15, device=args.device,
        eval_set=task.fixed_eval_set(512), out_dir=Path(__file__).parent / args.out,
        algorithm="PPO", lr=5e-5,
        config={"seed": args.seed, **algo.cfg, "task": "add2"},
    )
    print(metrics)
    plot_history(metrics, Path(__file__).parent / args.out / "curve.png",
                 title=f"PPO：两位数加法（准确率 {metrics['first_acc']:.2f} → {metrics['final_acc']:.2f}）")


if __name__ == "__main__":
    main()
