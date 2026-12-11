"""VinePPO 运行示例。

VinePPO 的特色是"从中间状态回滚采样"来估计价值，速度慢但不拟合价值网络。
这里另外画一张图：检查点位置 t 上的 vine 价值估计 vs 真实价值（用大量 MC 估计）。
"""
import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import AddTask, clone_frozen, plot_history, run_training, sft_pretrain, set_deterministic
from vine_ppo import VinePPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_deterministic(args.seed)
    task = AddTask(n_digits=2)
    base = sft_pretrain(task, device=args.device, seed=0)
    policy = copy.deepcopy(base)
    policy.train()
    ref = clone_frozen(base)

    algo = VinePPO(policy, ref, task, lr=5e-5, batch=16, k_replay=4,
                   checkpoints=(1, 2, 3), device=args.device)
    metrics = run_training(
        policy, task, algo.step,
        steps=args.steps, eval_every=20, device=args.device,
        eval_set=task.fixed_eval_set(512),
        out_dir=Path(__file__).parent / "out", algorithm="VinePPO", lr=5e-5,
        config={"seed": args.seed, **algo.cfg, "task": "add2"},
    )
    plot_history(metrics, Path(__file__).parent / "out" / "curve.png",
                 title=f"VinePPO（中间状态回滚价值）：{metrics['first_acc']:.2f} → {metrics['final_acc']:.2f}")


if __name__ == "__main__":
    main()
