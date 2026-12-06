# -*- coding: utf-8 -*-
"""tools/make_dataset_stats_fig.py —— 数据集尺寸统计图（给 3.1 节用）

输出：
    report/assets/dataset_size_stats.png   300 dpi
    report/assets/dataset_size_stats.json  统计数字
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

CJK = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei", "Microsoft YaHei"]


def setup_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams["font.sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def collect(cls: str):
    ws, hs = [], []
    for p in sorted(Path("data/raw", cls).glob("*.jpg")):
        with Image.open(p) as im:
            w, h = im.size
        ws.append(w)
        hs.append(h)
    return np.array(ws), np.array(hs)


def main() -> None:
    setup_font()
    out = Path("report/assets")
    out.mkdir(parents=True, exist_ok=True)

    rw, rh = collect("real")
    fw, fh = collect("fake")

    stats = {
        "real": {
            "n": int(len(rw)),
            "width": {"min": int(rw.min()), "median": float(np.median(rw)), "max": int(rw.max())},
            "height": {"min": int(rh.min()), "median": float(np.median(rh)), "max": int(rh.max())},
            "short_side_lt256": int((np.minimum(rw, rh) < 256).sum()),
            "top5": Counter(f"{w}x{h}" for w, h in zip(rw, rh)).most_common(5),
            "landscape": int((rw / rh > 1.25).sum()),
            "portrait": int((rw / rh < 0.8).sum()),
            "squareish": int(((rw / rh >= 0.8) & (rw / rh <= 1.25)).sum()),
        },
        "fake": {
            "n": int(len(fw)),
            "width": {"min": int(fw.min()), "median": float(np.median(fw)), "max": int(fw.max())},
            "height": {"min": int(fh.min()), "median": float(np.median(fh)), "max": int(fh.max())},
            "short_side_lt256": int((np.minimum(fw, fh) < 256).sum()),
            "top5": Counter(f"{w}x{h}" for w, h in zip(fw, fh)).most_common(5),
        },
    }
    (out / "dataset_size_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.hist(np.minimum(rw, rh), bins=50, color="#4c78a8", alpha=0.85, label="真实图像（短边）")
    ax.axvline(256, color="#d62728", ls="--", lw=1.8, label="统一缩放目标 256")
    ax.axvline(512, color="#2ca02c", ls=":", lw=1.8, label="生成图像短边均为 512")
    ax.set_xlabel("图像短边像素")
    ax.set_ylabel("数量")
    ax.set_title(f"真实图像短边分布（n={len(rw)}）", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1100)

    ax = axes[1]
    ratio = rw / rh
    ax.hist(np.log2(ratio), bins=60, color="#f58518", alpha=0.85, label="真实图像宽高比")
    ax.axvline(0, color="#d62728", ls="--", lw=1.8, label="宽高比 = 1（正方形）")
    ax.set_xlabel("log₂(W / H)（宽高比对数）")
    ax.set_ylabel("数量")
    ax.set_title(f"真实图像宽高比分布（横图 {stats['real']['landscape']} / 竖图 {stats['real']['portrait']}）",
                 fontweight="bold")
    ax.legend(fontsize=9)

    fig.suptitle("数据集尺寸统计：真实图像尺寸各异，AI 生成图像统一为 512×512",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save = out / "dataset_size_stats.png"
    fig.savefig(save, dpi=300)
    print("saved", save)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
