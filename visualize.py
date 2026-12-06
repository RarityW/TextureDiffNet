# -*- coding: utf-8 -*-
"""visualize.py —— 论文实验图件生成（全部 300 dpi PNG）

读取 train_and_eval.py 产出的 history/ 与 preds/，生成 5 张图：

    outputs/figures/loss_acc_curves.png      5 个模型的训练/验证 Loss、Accuracy 曲线
    outputs/figures/confusion_matrices.png   TextureDiffNet vs ResNet18Baseline 混淆矩阵
    outputs/figures/roc_curves.png           5 个模型测试集 ROC 曲线与 AUC
    outputs/figures/texture_process_vis.png  原图 -> 富纹理拼图 -> 贫纹理拼图 -> 高通残差
    outputs/figures/error_cases.png          正确 2 张 + 错误 2 张（FP、FN）归因用图

单独运行：
    python visualize.py --output_dir outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_curve, auc

from dataset import build_transforms
from models import HighPassResidual, build_model, count_params, select_texture_patches

# ---------------------------------------------------------------- 全局样式

# 按优先级尝试的中文字体；找不到就退回英文 DejaVu Sans（下方所有标注均为英文，不会乱码）
_CJK_FONTS = [
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans CN",
    "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "SimHei", "Microsoft YaHei",
]

MODEL_COLORS = {
    "BasicCNN": "#8c8c8c",
    "ResNet18Baseline": "#1f77b4",
    "TextureDiffNet": "#d62728",
    "OnlyRichNet": "#2ca02c",
    "OnlyPoorNet": "#ff7f0e",
}


def setup_matplotlib():
    """配置 Agg 后端与 300dpi 输出，避免服务器无显示环境下报错。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "legend.frameon": False,
    })

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_FONTS:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name] + plt.rcParams["font.sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
            break
    return plt


# ---------------------------------------------------------------- 数据读取


def load_histories(out_dir: Path) -> Dict[str, Dict[str, List[float]]]:
    histories = {}
    for p in sorted((out_dir / "history").glob("*.json")):
        histories[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return histories


def load_preds(out_dir: Path, name: str) -> Optional[Dict[str, np.ndarray]]:
    p = out_dir / "preds" / f"{name}_test_preds.npz"
    if not p.exists():
        return None
    data = np.load(p, allow_pickle=True)
    return {"probs": data["probs"], "labels": data["labels"], "paths": data["paths"]}


def _ordered_names(histories: Dict[str, Dict]) -> List[str]:
    """固定绘图顺序：Baseline -> 本文模型 -> 消融。"""
    order = ["BasicCNN", "ResNet18Baseline", "TextureDiffNet", "OnlyRichNet", "OnlyPoorNet"]
    return [n for n in order if n in histories]


# ---------------------------------------------------------------- 图 1：收敛曲线


def plot_loss_acc_curves(out_dir: Path, plt) -> Path:
    histories = load_histories(out_dir)
    names = _ordered_names(histories)
    if not names:
        raise FileNotFoundError("未找到 outputs/history/*.json，请先运行 train_and_eval.py")

    cols = len(names)
    fig, axes = plt.subplots(2, cols, figsize=(3.6 * cols, 6.4), squeeze=False)

    for j, name in enumerate(names):
        h = histories[name]
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        color = MODEL_COLORS.get(name, "#333333")

        ax = axes[0][j]
        ax.plot(epochs, h["train_loss"], color=color, lw=2, marker="o", ms=3, label="Train")
        ax.plot(epochs, h["val_loss"], color=color, lw=2, ls="--", marker="s", ms=3, label="Val")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Epoch")
        if j == 0:
            ax.set_ylabel("BCE Loss")
        ax.legend(loc="upper right", fontsize=9)

        ax = axes[1][j]
        ax.plot(epochs, h["train_acc"], color=color, lw=2, marker="o", ms=3, label="Train")
        ax.plot(epochs, h["val_acc"], color=color, lw=2, ls="--", marker="s", ms=3, label="Val")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1.02)
        if j == 0:
            ax.set_ylabel("Accuracy")
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("Training / Validation Convergence of Five Models", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_path = out_dir / "figures" / "loss_acc_curves.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- 图 2：混淆矩阵


def plot_confusion_matrices(out_dir: Path, plt) -> Path:
    targets = [("TextureDiffNet", "Proposed: TextureDiffNet"), ("ResNet18Baseline", "Baseline: ResNet18")]
    available = [(n, t) for n, t in targets if load_preds(out_dir, n) is not None]
    if not available:
        raise FileNotFoundError("未找到测试集预测文件，无法绘制混淆矩阵")

    fig, axes = plt.subplots(1, len(available), figsize=(5.2 * len(available), 4.6), squeeze=False)
    for ax, (name, title) in zip(axes[0], available):
        d = load_preds(out_dir, name)
        labels = d["labels"].astype(int)
        preds = (d["probs"] >= 0.5).astype(int)
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Real", "Fake"])
        ax.set_yticklabels(["Real", "Fake"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(title, fontweight="bold")
        ax.grid(False)

        for i in range(2):
            for k in range(2):
                ax.text(
                    k, i, f"{cm[i, k]}\n({cm_norm[i, k] * 100:.1f}%)",
                    ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if cm_norm[i, k] > 0.55 else "#222222",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized ratio")

    fig.suptitle("Confusion Matrices on Test Set", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_path = out_dir / "figures" / "confusion_matrices.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- 图 3：ROC


def plot_roc_curves(out_dir: Path, plt) -> Path:
    names = [n for n in _ordered_names(load_histories(out_dir)) if load_preds(out_dir, n) is not None]
    if not names:
        raise FileNotFoundError("未找到测试集预测文件，无法绘制 ROC 曲线")

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    for name in names:
        d = load_preds(out_dir, name)
        labels, probs = d["labels"].astype(int), d["probs"].astype(float)
        if len(np.unique(labels)) < 2:
            continue
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.2, color=MODEL_COLORS.get(name, None),
                label=f"{name}  (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random guess")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.01)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves of Five Models on Test Set", fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    save_path = out_dir / "figures" / "roc_curves.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- 图 4：纹理处理流程


def _load_image_tensor(path: str, image_size: int = 256) -> torch.Tensor:
    tf = build_transforms(image_size, train=False)
    img = Image.open(path).convert("RGB")
    return tf(img).unsqueeze(0)


def _pick_sample(preds: Dict[str, np.ndarray], label: int) -> Optional[Tuple[str, float]]:
    """从测试集中挑一张指定真实标签的样本，返回 (路径, 预测概率)。"""
    idx = np.where(preds["labels"].astype(int) == label)[0]
    if len(idx) == 0:
        return None
    return str(preds["paths"][idx[0]]), float(preds["probs"][idx[0]])


def plot_texture_process(out_dir: Path, plt, image_size: int = 256) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = load_preds(out_dir, "TextureDiffNet")
    if preds is None:
        preds = next((load_preds(out_dir, n) for n in _ordered_names(load_histories(out_dir))
                      if load_preds(out_dir, n) is not None), None)
    if preds is None:
        raise FileNotFoundError("未找到测试集预测文件，无法挑选样本")

    real_sample = _pick_sample(preds, 0)
    fake_sample = _pick_sample(preds, 1)
    if real_sample is None or fake_sample is None:
        raise RuntimeError("测试集中缺少 real 或 fake 样本")

    model = build_model("TextureDiffNet").to(device).eval()
    ckpt = out_dir / "checkpoints" / "TextureDiffNet_best.pth"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])

    high_pass = HighPassResidual(3).to(device)
    rows = [("Real image", real_sample), ("AI-generated (fake)", fake_sample)]

    fig, axes = plt.subplots(len(rows), 4, figsize=(16.5, 4.4 * len(rows)), squeeze=False)
    col_titles = ["Original (256x256)", "Rich-texture reconstruction (128x128)",
                  "Poor-texture reconstruction (128x128)", "High-pass residual of rich map"]

    for r, (row_title, (path, prob)) in enumerate(rows):
        x = _load_image_tensor(path, image_size).to(device)
        with torch.no_grad():
            rich, poor = select_texture_patches(x)
            rich_res = high_pass(rich)

        disp_orig = x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        disp_rich = rich[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        disp_poor = poor[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        resid = rich_res[0].abs().mean(dim=0).cpu().numpy()

        panels = [
            (disp_orig, "gray" if disp_orig.ndim == 2 else None, None if disp_orig.ndim == 2 else (0, 1)),
            (disp_rich, None, (0, 1)),
            (disp_poor, None, (0, 1)),
            (resid, "magma", None),
        ]
        for c, (img, cmap, vlim) in enumerate(panels):
            ax = axes[r][c]
            if cmap == "gray":
                ax.imshow(img, cmap="gray")
            elif c == 3:
                vmax = np.percentile(resid, 99) + 1e-8
                ax.imshow(img, cmap="magma", vmin=0, vmax=vmax)
            else:
                ax.imshow(img, vmin=vlim[0], vmax=vlim[1])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(row_title, fontsize=13, fontweight="bold")
                ax.text(0.02, -0.06, f"P(fake) = {prob:.3f}", transform=ax.transAxes,
                        fontsize=10, color="#333333")

    fig.suptitle("Texture Patch Selection and High-Pass Residual Pipeline", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_path = out_dir / "figures" / "texture_process_vis.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- 图 5：错误样本


def plot_error_cases(out_dir: Path, plt) -> Path:
    preds = load_preds(out_dir, "TextureDiffNet")
    if preds is None:
        raise FileNotFoundError("未找到 TextureDiffNet 的预测文件，无法绘制错误样本")

    labels = preds["labels"].astype(int)
    probs = preds["probs"].astype(float)
    preds_bin = (probs >= 0.5).astype(int)
    paths = preds["paths"]

    def find(mask: np.ndarray) -> Optional[int]:
        idx = np.where(mask)[0]
        return int(idx[0]) if len(idx) else None

    picked: List[Tuple[int, str]] = []
    # 2 张预测正确：优先各取一张真实 / 生成
    i = find((preds_bin == labels) & (labels == 0))
    if i is not None:
        picked.append((i, "Correct (real)"))
    i = find((preds_bin == labels) & (labels == 1))
    if i is not None:
        picked.append((i, "Correct (fake)"))
    # 错误：1 个 FP（真被判假）+ 1 个 FN（假被判真）
    i = find((labels == 0) & (preds_bin == 1))
    if i is not None:
        picked.append((i, "False Positive"))
    i = find((labels == 1) & (preds_bin == 0))
    if i is not None:
        picked.append((i, "False Negative"))

    # 极端情况下（测试集太小）用其它错误样本补齐
    if len(picked) < 4:
        for idx in np.where(preds_bin != labels)[0]:
            if all(int(idx) != p[0] for p in picked):
                picked.append((int(idx), "Misclassified"))
            if len(picked) >= 4:
                break

    if not picked:
        raise RuntimeError("测试集上没有可展示的样本")

    fig, axes = plt.subplots(1, len(picked), figsize=(4.2 * len(picked), 4.6), squeeze=False)
    for ax, (idx, tag) in zip(axes[0], picked):
        img = Image.open(str(paths[idx])).convert("RGB")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        true_name = "fake" if labels[idx] == 1 else "real"
        color = "#2ca02c" if preds_bin[idx] == labels[idx] else "#d62728"
        ax.set_title(
            f"{tag}\nTrue: {true_name} | P(fake) = {probs[idx]:.3f}",
            fontsize=11, fontweight="bold", color=color,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

    fig.suptitle("Error Analysis of TextureDiffNet (green = correct, red = wrong)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_path = out_dir / "figures" / "error_cases.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------- 入口


def make_all_figures(output_dir: str = "outputs") -> List[Path]:
    """依次生成全部 5 张图，单张失败不影响其它图。"""
    out_dir = Path(output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    plt = setup_matplotlib()

    jobs = [
        ("loss_acc_curves", lambda: plot_loss_acc_curves(out_dir, plt)),
        ("confusion_matrices", lambda: plot_confusion_matrices(out_dir, plt)),
        ("roc_curves", lambda: plot_roc_curves(out_dir, plt)),
        ("texture_process_vis", lambda: plot_texture_process(out_dir, plt)),
        ("error_cases", lambda: plot_error_cases(out_dir, plt)),
    ]

    saved: List[Path] = []
    for name, fn in jobs:
        try:
            path = fn()
            saved.append(path)
            print(f"[figures] 已保存 {path}")
        except Exception as exc:
            print(f"[figures] 跳过 {name}: {exc}")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paper evaluation figures")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()
    make_all_figures(args.output_dir)
