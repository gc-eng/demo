"""一键对比所有算法：同一个 SFT 基座、同一评测集、同样步数。

运行：
    python compare_all.py                # 全部算法（GPU 约 1~2 分钟）
    python compare_all.py --steps 100    # 缩短训练
结果写入 compare_out/compare.png 和 compare_out/summary.json。
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import AddTask, clone_frozen, eval_accuracy, run_training, sft_pretrain, set_deterministic
from dapo import DAPO
from dpo import DPO
from grpo import GRPO
from gspo import GSPO
from kl_regularized import GRPOWithKL
from ppo import PPO
from reinforce_pp import ReinforcePlusPlus
from rlft import RLFT
from rloo import RLOO
from vine_ppo import VinePPO


def build_runners(task, device):
    """每个条目返回 (名称, 构造器, 超参数)。所有算法 lr 统一为 5e-5。"""
    return [
        ("PPO",       lambda p, r: PPO(p, r, task, lr=5e-5, device=device),               5e-5),
        ("GRPO",      lambda p, r: GRPO(p, r, task, lr=5e-5, n_group=8, device=device),   5e-5),
        ("DAPO",      lambda p, r: DAPO(p, r, task, lr=5e-5, n_group=8, device=device),   5e-5),
        ("GSPO",      lambda p, r: GSPO(p, r, task, lr=5e-5, n_group=8, device=device),   5e-5),
        ("RLOO",      lambda p, r: RLOO(p, r, task, lr=5e-5, n_group=8, device=device),   5e-5),
        ("REIN++",    lambda p, r: ReinforcePlusPlus(p, r, task, lr=5e-5, device=device), 5e-5),
        ("VinePPO",   lambda p, r: VinePPO(p, r, task, lr=5e-5, batch=16, device=device), 5e-5),
        ("KL-GRPO",   lambda p, r: GRPOWithKL(p, r, task, lr=5e-5, beta=0.05, device=device), 5e-5),
        ("DPO",       lambda p, r: DPO(p, r, task, lr=5e-5, beta=0.1, device=device),     5e-5),
        ("RLFT-fwd",  lambda p, r: RLFT(p, r, task, lr=5e-5, beta=0.1,
                                        direction="forward", device=device),             5e-5),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 170      # 中文小字号在低 dpi 下会糊成一团

    set_deterministic(args.seed)
    task = AddTask(n_digits=2)
    base = sft_pretrain(task, device=args.device, seed=0)
    eval_set = task.fixed_eval_set(512)
    base_acc = eval_accuracy(base, task, eval_set, args.device)
    print(f"SFT 基座准确率 = {base_acc:.3f}\n")

    out_dir = HERE / "compare_out"
    results = {"base_acc": round(base_acc, 4), "runs": {}}
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.axhline(base_acc, color="#888", ls=":", lw=1.2, label=f"SFT 基座 {base_acc:.2f}")

    for name, make_algo, lr in build_runners(task, args.device):
        print(f"===== {name} =====")
        set_deterministic(args.seed)
        policy = copy.deepcopy(base)
        policy.train()
        ref = clone_frozen(base)
        algo = make_algo(policy, ref)
        m = run_training(
            policy, task, algo.step, steps=args.steps, eval_every=args.eval_every,
            device=args.device, eval_set=eval_set,
            out_dir=out_dir / name, algorithm=name, lr=lr,
            config={"seed": args.seed, **algo.cfg, "task": "add2"},
        )
        results["runs"][name] = {"first": m["first_acc"], "final": m["final_acc"],
                                 "history": m["history"]}
        ax.plot(m["history"]["step"], m["history"]["acc"], "o-", ms=2.5, lw=1.4, label=name)

    ax.set_xlabel("训练步数", fontsize=11)
    ax.set_ylabel("评测准确率（贪心解码）", fontsize=11)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, ncol=2, loc="lower right", framealpha=0.95)
    ax.set_title("Section 6.2.4 单轮 RL 算法对比（两位数加法，可验证奖励）", fontsize=12, pad=10)
    fig.tight_layout()
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / "compare.png", dpi=170)
    plt.close(fig)

    (out_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"\n结果已写入 {out_dir}/compare.png 与 summary.json")


if __name__ == "__main__":
    main()
