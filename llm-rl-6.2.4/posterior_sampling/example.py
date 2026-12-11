"""推理时后验采样示例：best-of-N 的 test-time 缩放曲线（不需要训练）。

运行：python example.py
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import AddTask, sft_pretrain, set_deterministic
from posterior_sampling import PosteriorSampler, scaling_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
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

    print("=== best-of-N 缩放曲线 ===")
    curve = scaling_curve(base, task, eval_set, ns=(1, 2, 4, 8, 16, 32), device=args.device)

    print("\n=== 温度/幂分布采样（Eq. 6.49）===")
    sampler = PosteriorSampler(base, task, device=args.device)
    prompts, a, b = eval_set
    prompts = prompts.to(args.device)
    alphas = [0.5, 0.8, 1.0, 1.25, 2.0]
    accs = []
    for alpha in alphas:
        acc = float(sampler.tempered(prompts, a, b, alpha))
        accs.append(acc)
        print(f"alpha={alpha:4.2f} | 准确率 {acc:.3f}")

    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(list(curve.keys()), list(curve.values()), "o-", color="#2563eb")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("采样次数 N（best-of-N）")
    ax.set_ylabel("准确率")
    ax.set_title("推理时缩放：多采样 + 选最优", fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "scaling_curve.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(alphas, accs, "s-", color="#ea580c")
    ax.set_xlabel("alpha（pi_ref^alpha 的指数）")
    ax.set_ylabel("准确率")
    ax.set_title("幂分布采样：锐化 vs 平坦化", fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "tempered.png", dpi=170)
    print(f"图已保存到 {out}/scaling_curve.png, {out}/tempered.png")


if __name__ == "__main__":
    main()
