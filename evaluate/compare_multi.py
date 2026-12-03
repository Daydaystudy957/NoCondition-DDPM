"""临时脚本：多组 S2/L2 对比图（验证集 + 多个生成方面放同一张图）。

用法：
    python compare_multi.py \
        --group "无条件:./outputs/uncond" \
        --group "有条件:./outputs/cond" \
        --ref ./data/val
"""
import argparse
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from s2_correlation import sample_s2_curves
from l2_correlation import sample_l2_curves


def load_files(path):
    files = sorted(glob.glob(os.path.join(path, "*_label.npy")))
    if not files:
        print(f"[警告] {path} 里没有 *_label.npy")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True,
                    help="标签:目录，如 '无条件:./outputs/uncond'，可多次指定")
    ap.add_argument("--ref", default=None, help="验证集目录")
    ap.add_argument("--ref-num", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-r", type=int, default=32)
    args = ap.parse_args()

    groups = []
    for g in args.group:
        label, path = g.split(":", 1)
        files = load_files(path)
        groups.append((label, files))
        print(f"{label}: {len(files)} 个样本")

    ref_files = None
    if args.ref:
        all_ref = sorted(glob.glob(os.path.join(args.ref, "*.npy")))
        rng = np.random.default_rng(args.seed)
        n = min(args.ref_num, len(all_ref))
        ref_files = list(rng.choice(all_ref, size=n, replace=False))
        print(f"验证集: 随机 {n} 个（seed={args.seed}）")

    phase_names = ["Phase 0 (Pore)", "Phase 1 (Hydrate)", "Phase 2 (Unhydrated)"]
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(groups), 1)))

    # ---- S2 图 ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for p in range(3):
        ax = axes[p]
        for (label, files), c in zip(groups, colors):
            r, means = sample_s2_curves(files, args.max_r)
            ax.plot(r, means[p], "-", color=c, lw=2, label=label)
        if ref_files is not None:
            r, ref_means = sample_s2_curves(ref_files, args.max_r)
            ax.plot(r, ref_means[p], "--", color="gray", lw=2, label="Validation")
        ax.set_xlabel("Distance r (voxel)")
        ax.set_ylabel("S2(r)")
        ax.set_title(phase_names[p])
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("S2 two-point correlation", y=1.02)
    plt.tight_layout()
    plt.savefig("s2_multi.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存 s2_multi.png")

    # ---- L2 图 ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for p in range(3):
        ax = axes[p]
        for (label, files), c in zip(groups, colors):
            r, means = sample_l2_curves(files, args.max_r)
            ax.plot(r, means[p], "-", color=c, lw=2, label=label)
        if ref_files is not None:
            r, ref_means = sample_l2_curves(ref_files, args.max_r)
            ax.plot(r, ref_means[p], "--", color="gray", lw=2, label="Validation")
        ax.set_xlabel("Distance r (voxel)")
        ax.set_ylabel("L2(r)")
        ax.set_title(phase_names[p])
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("L2 lineal path function", y=1.02)
    plt.tight_layout()
    plt.savefig("l2_multi.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存 l2_multi.png")


if __name__ == "__main__":
    main()
