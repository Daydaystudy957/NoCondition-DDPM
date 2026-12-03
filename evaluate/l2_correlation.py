"""计算并绘制三相微结构的线性路径函数 L2(r) 对比图。

L2_i(r) = 长度为 r 的线段从头到尾完全落在相 i 内的概率。
l2[0] = 体积分数；l2[r] 随 r 增大衰减，衰减越慢说明该相的连续块越长、连通性越好。
分相分别计算，沿 x/y/z 三方向各算一遍再平均（各向同性近似）。

用法（批量对比生成样本 vs 验证集，直接出 PNG 图）：
    python l2_correlation.py --dir ./outputs/sample --ref ./data/val --ref-num 10
"""
import argparse
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 服务器无显示，用非交互后端
import matplotlib.pyplot as plt


def l2_along_axis(indicator, axis, max_r):
    """沿某个轴计算 L2(r)。indicator: (D,H,W) 0/1 数组。"""
    I = np.moveaxis(indicator, axis, -1)   # (..., L)
    L = I.shape[-1]
    flat = I.reshape(-1, L)                 # (N_lines, L)
    N = flat.shape[0]

    max_r = min(max_r, L - 1)
    l2 = np.zeros(max_r + 1)
    l2[0] = float(flat.mean())              # r=0 是体积分数

    # 前缀和，用于快速求每个滑动窗口的和
    cum = np.zeros((N, L + 1))
    cum[:, 1:] = np.cumsum(flat, axis=1)

    for r in range(1, max_r + 1):
        win = r + 1                              # 线段长度 r 对应 r+1 个连续体素
        window_sum = cum[:, win:] - cum[:, :-win]  # (N, L-win+1)，窗口 [j, j+win)
        count = int((window_sum == win).sum())   # 窗口内全为 1（连续 win 个都在相内）
        total = N * (L - win + 1)
        l2[r] = count / total
    return l2


def l2_isotropic(label, phase, max_r=32):
    """计算相 phase 的各向同性 L2(r)，返回 (r_values, l2_values)。"""
    indicator = (label == phase).astype(np.float64)
    vals = [l2_along_axis(indicator, axis, max_r) for axis in range(3)]
    l2 = np.mean(vals, axis=0)
    return np.arange(len(l2)).astype(float), l2


def sample_l2_curves(files, max_r=32, num_phases=3):
    """对多个样本计算平均 L2 曲线。返回 (r, [各相平均曲线])。"""
    acc = [[] for _ in range(num_phases)]
    r = None
    for f in files:
        lab = np.load(f)
        for p in range(num_phases):
            r, l2 = l2_isotropic(lab, p, max_r)
            acc[p].append(l2)
    means = [np.mean(acc[p], axis=0) for p in range(num_phases)]
    return r, means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="生成样本目录（含 *_label.npy）")
    ap.add_argument("--ref", default=None, help="参考目录（如验证集）")
    ap.add_argument("--ref-num", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-r", type=int, default=32, help="最大距离（体素）")
    ap.add_argument("--out", default=None, help="输出图片路径（默认存到生成样本目录下）")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*_label.npy")))
    if not files:
        print(f"[警告] {args.dir} 里没有 *_label.npy")
        return

    r, gen_means = sample_l2_curves(files, args.max_r)
    print(f"生成样本：{len(files)} 个")

    ref_means = None
    if args.ref:
        ref_files = sorted(glob.glob(os.path.join(args.ref, "*.npy")))
        rng = np.random.default_rng(args.seed)
        n = min(args.ref_num, len(ref_files))
        chosen = rng.choice(ref_files, size=n, replace=False)
        _, ref_means = sample_l2_curves(chosen, args.max_r)
        print(f"验证集参考：随机 {n} 个（seed={args.seed}）")

    phase_names = ["Phase 0 (Pore)", "Phase 1 (Hydrate)", "Phase 2 (Unhydrated)"]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for p in range(3):
        ax = axes[p]
        ax.plot(r, gen_means[p], "-", color=colors[p], lw=2, label="Generated")
        if ref_means is not None:
            ax.plot(r, ref_means[p], "--", color="gray", lw=2, label="Validation")
        ax.set_xlabel("Distance r (voxel)")
        ax.set_ylabel("L2(r)")
        ax.set_title(phase_names[p])
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle("L2 lineal path function (generated vs validation)", y=1.02)
    plt.tight_layout()
    out_path = args.out if args.out else os.path.join(args.dir, "l2_comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"已保存图片: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
