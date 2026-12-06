# -*- coding: utf-8 -*-
"""tools/plot_robustness_combined.py —— 把原始模型与 JPEG 增强模型画在同一张图上"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
ORDER = ["clean", "jpeg95", "jpeg90", "jpeg70", "jpeg50", "blur1.0"]
COLORS = {"BasicCNN": "#8c8c8c", "ResNet18Baseline": "#1f77b4", "TextureDiffNet": "#d62728",
          "OnlyRichNet": "#2ca02c", "OnlyPoorNet": "#ff7f0e"}


def main() -> None:
    df = pd.read_csv(OUT / "robustness.csv")
    frames = [df]
    aug_path = OUT / "robustness_aug.csv"
    if aug_path.exists():
        frames.append(pd.read_csv(aug_path))
    all_df = pd.concat(frames, ignore_index=True)

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
                         "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
    xs = range(len(ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for metric, ax, title in (("Accuracy", axes[0], "Accuracy under degradation"),
                              ("AUC", axes[1], "ROC-AUC under degradation")):
        for model in all_df["Model"].unique():
            sub = all_df[all_df["Model"] == model].set_index("Condition")
            vals = [sub.loc[c, metric] if c in sub.index else float("nan") for c in ORDER]
            base = model.replace("_aug", "")
            is_aug = model.endswith("_aug")
            ax.plot(xs, vals, "-o" if not is_aug else "--s", lw=2.2 if is_aug else 1.8,
                    ms=5, color=COLORS.get(base, "#7f7f7f"),
                    alpha=1.0 if is_aug else 0.75,
                    label=model)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(ORDER, rotation=12)
        ax.set_xlabel("Degradation setting")
        ax.set_ylabel(metric)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.4, 1.01)
        ax.legend(fontsize=8.5, loc="lower left", ncol=2)
    fig.suptitle("Robustness: Baseline Models vs JPEG-Augmented TextureDiffNet",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save = OUT / "figures" / "robustness_curves.png"
    fig.savefig(save, dpi=300)
    print("saved", save)
    print(all_df.pivot_table(index="Model", columns="Condition", values="Accuracy")[ORDER].round(4))


if __name__ == "__main__":
    main()
