# -*- coding: utf-8 -*-
"""tools/make_figures_extra.py —— 论文补充插图（中文标注，300 dpi）

生成：
    report/assets/dataset_samples.png   数据集样例：real（尺寸不一）vs fake（512×512）
    report/assets/architecture_cn.png   TextureDiffNet 中文结构示意图

用法：
    python tools/make_figures_extra.py --data_dir data/raw --out report/assets
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

CJK_FONTS = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans CN",
             "WenQuanYi Zen Hei", "SimHei", "Microsoft YaHei"]


def setup_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams["font.sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


# ---------------------------------------------------------------- 数据集样例
def plot_dataset_samples(data_dir: Path, out_path: Path, seed: int = 0) -> None:
    rng = random.Random(seed)
    rows = [("real", "真实图像（ImageNet 原图，尺寸不一）"), ("fake", "AI 生成图像（SD v1.4，512×512）")]
    cols = 4

    fig, axes = plt.subplots(2, cols, figsize=(13, 6.6))
    for r, (cls, title) in enumerate(rows):
        files = sorted((data_dir / cls).glob("*.jpg"))
        picks = rng.sample(files, cols)
        for c, p in enumerate(picks):
            ax = axes[r][c]
            with Image.open(p) as im:
                ax.imshow(im.convert("RGB"))
                w, h = im.size
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.2)
            ax.set_xlabel(f"{w}×{h}", fontsize=10)
            if c == 0:
                ax.set_ylabel(title, fontsize=12, fontweight="bold")
    fig.suptitle("数据集样例对比：真实图像与 AI 生成图像", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- 中文结构图
def box(ax, x, y, w, h, title, sub, face, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                linewidth=1.8, facecolor=face, edgecolor=edge, zorder=2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=14.5, fontweight="bold", zorder=3)
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=11.5,
            color="#333333", zorder=3)


def arrow(ax, p1, p2, color="#444444", style="-|>", lw=1.8, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=18,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def plot_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15.0, 6.2))
    ax.set_xlim(0, 16.6)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    C_IN, C_SPLIT = ("#eaf2fb", "#2b6cb0"), ("#fdf3e3", "#dd8d1f")
    C_RICH, C_POOR = ("#fdeeee", "#c0392b"), ("#eaf6f8", "#1f7a8c")
    C_HP, C_BB, C_FUSE = ("#f2ecf8", "#7d3c98"), ("#e9f7ef", "#1e8449"), ("#fff8e1", "#b7791f")

    box(ax, 0.20, 2.35, 1.65, 1.6, "输入图像", "RGB 张量\n[B, 3, 256, 256]", *C_IN)
    box(ax, 2.30, 2.35, 2.25, 1.6, "切块与四方向打分", "64 块 32×32\n水平/垂直/主对角/副对角", *C_SPLIT)
    arrow(ax, (1.87, 3.15), (2.28, 3.15))

    box(ax, 5.20, 4.15, 2.05, 1.35, "富纹理重构图", "Top-16 块 → 4×4\n[B, 3, 128, 128]", *C_RICH)
    box(ax, 5.20, 0.85, 2.05, 1.35, "贫纹理重构图", "Bottom-16 块 → 4×4\n[B, 3, 128, 128]", *C_POOR)
    arrow(ax, (4.57, 3.45), (5.18, 4.65), color="#c0392b", rad=-0.12)
    arrow(ax, (4.57, 2.85), (5.18, 1.65), color="#1f7a8c", rad=0.12)
    ax.text(4.68, 4.30, "Top-16", fontsize=10.5, color="#c0392b", fontweight="bold",
            ha="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=4)
    ax.text(4.65, 1.85, "Bottom-16", fontsize=10.5, color="#1f7a8c", fontweight="bold",
            ha="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=4)

    box(ax, 7.65, 4.15, 2.35, 1.35, "冻结 SRM 高通层", "3 个 3×3 核（不参与训练）\n[B, 3, 128, 128]", *C_HP)
    box(ax, 7.65, 0.85, 2.35, 1.35, "冻结 SRM 高通层", "3 个 3×3 核（不参与训练）\n[B, 3, 128, 128]", *C_HP)
    arrow(ax, (7.27, 4.82), (7.63, 4.82))
    arrow(ax, (7.27, 1.52), (7.63, 1.52))

    # 共享主干（大框）
    ax.add_patch(FancyBboxPatch((10.35, 0.55), 2.65, 5.25, boxstyle="round,pad=0.02,rounding_size=0.04",
                                linewidth=2.0, linestyle="--", facecolor=C_BB[0], edgecolor=C_BB[1], zorder=1))
    ax.text(11.67, 5.58, "权值共享轻量 ResNet-18", ha="center", fontsize=12.5,
            fontweight="bold", color=C_BB[1])
    box(ax, 10.52, 3.85, 2.30, 1.15, "共享主干（分支一）", "32→64→128→256\nGAP → $F_{rich}$ [B,256]", *C_BB)
    box(ax, 10.52, 1.30, 2.30, 1.15, "共享主干（分支二）", "32→64→128→256\nGAP → $F_{poor}$ [B,256]", *C_BB)
    arrow(ax, (10.02, 4.82), (10.50, 4.45))
    arrow(ax, (10.02, 1.52), (10.50, 1.90))

    box(ax, 13.38, 2.40, 1.48, 1.60, "差异融合", "$[F_{rich}, F_{poor},$\n$|F_{rich}-F_{poor}|]$\n[B, 768]", *C_FUSE)
    arrow(ax, (12.84, 4.35), (13.36, 3.55), rad=-0.10)
    arrow(ax, (12.84, 1.85), (13.36, 2.85), rad=0.10)

    box(ax, 15.18, 2.45, 1.25, 1.50, "分类头", "FC 768→256\nReLU+Dropout\nFC 256→1", *C_IN)
    arrow(ax, (14.88, 3.20), (15.16, 3.20))

    ax.text(8.3, 6.22, "TextureDiffNet 整体结构（可训练参数 2.99 M）",
            ha="center", fontsize=17, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--out", default="report/assets")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    font = setup_font()
    print(f"[font] 使用中文字体: {font}")

    plot_dataset_samples(Path(args.data_dir), out / "dataset_samples.png")
    print(f"[fig] {out / 'dataset_samples.png'}")
    plot_architecture(out / "architecture_cn.png")
    print(f"[fig] {out / 'architecture_cn.png'}")


if __name__ == "__main__":
    main()
