"""KL 正则化示例：先对比三种 KL 估计量的偏差/方差，再跑带 KL 惩罚的 GRPO。

运行：python example.py
"""
import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import AddTask, clone_frozen, plot_history, run_training, sft_pretrain, set_deterministic
from kl_regularized import GRPOWithKL, exact_kl


@torch.no_grad()
def compare_estimators(device, trials=20000):
    """让 q = pi_old（稍微偏离 p = pi_ref），比较 k1/k2/k3 的均值与方差。"""
    torch.manual_seed(0)
    V = 15
    logits_p = torch.randn(V, device=device) * 2
    # q 是 p 加噪声后的分布
    logits_q = logits_p + torch.randn(V, device=device) * 0.5
    logp = F.log_softmax(logits_p, -1)
    logq = F.log_softmax(logits_q, -1)
    true_kl = float((logq.exp() * (logq - logp)).sum())   # 全词表精确值

    # 用 multinomial 批量采样，按单 token 估计，重复 trials 次
    q = logq.exp()
    samples = torch.multinomial(q.expand(trials, V), 1).squeeze(-1)
    log_r = (logq - logp)[samples]
    r = log_r.exp()
    k1, k2, k3 = log_r, 0.5 * log_r ** 2, (r - 1) - log_r

    print(f"精确 KL(q||p) = {true_kl:.6f}")
    for name, k in [("k1 = log r", k1), ("k2 = ½(log r)²", k2), ("k3 = (r−1)−log r", k3)]:
        print(f"  {name:20s} 均值 {k.mean():.6f}  偏差 {k.mean()-true_kl:+.6f}  标准差 {k.std():.6f}")
    return true_kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--estimator", default="k3", choices=["k1", "k2", "k3"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("=== 1) 三种 KL 估计量对比（单 token，2 万次采样）===")
    compare_estimators(args.device)

    print(f"\n=== 2) 带 KL 惩罚的 GRPO（估计量 {args.estimator}）===")
    set_deterministic(args.seed)
    task = AddTask(n_digits=2)
    base = sft_pretrain(task, device=args.device, seed=0)
    policy = copy.deepcopy(base)
    policy.train()
    ref = clone_frozen(base)

    algo = GRPOWithKL(policy, ref, task, lr=5e-5, n_group=8, beta=0.05,
                      kl_estimator=args.estimator, device=args.device)
    metrics = run_training(
        policy, task, algo.step,
        steps=args.steps, eval_every=15, device=args.device,
        eval_set=task.fixed_eval_set(512),
        out_dir=Path(__file__).parent / "out", algorithm=f"GRPO+KL({args.estimator})",
        lr=5e-5, config={"seed": args.seed, **algo.cfg, "task": "add2"},
    )
    plot_history(metrics, Path(__file__).parent / "out" / "curve.png",
                 title=f"GRPO + KL（{args.estimator}）：{metrics['first_acc']:.2f} → {metrics['final_acc']:.2f}")


if __name__ == "__main__":
    main()
