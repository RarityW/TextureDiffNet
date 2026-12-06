# -*- coding: utf-8 -*-
"""tools/robustness_eval.py —— 用已训练权重做「退化鲁棒性 + 推理耗时」评估（不重新训练）

为什么值得做：验证在真实传播退化与推理延迟场景下的实际表现。
本脚本直接在测试集上模拟微信/微博等平台的再压缩，量化模型掉点，几分钟出结果。

评估条件
--------
clean（原始） / JPEG QF=95,90,70,50 / Gaussian Blur σ=1.0

产物
----
    outputs/robustness.csv          各模型 × 各条件的 Acc/P/R/F1/AUC
    outputs/latency.csv             单张推理耗时（batch=1，中位数）与 FPS
    outputs/figures/robustness_curves.png   两张子图：Accuracy / AUC 随退化程度变化

用法
----
python tools/robustness_eval.py --data_dir data/raw --output_dir outputs
python tools/robustness_eval.py --models TextureDiffNet,ResNet18Baseline --quality 90,70,50
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import AIImageDataset, build_dataloaders  # noqa: E402
from models import MODEL_NAMES, build_model, count_params  # noqa: E402
from train_and_eval import compute_metrics  # noqa: E402

RESIZE = None  # 在 main 里按 image_size 构建
TO_TENSOR = transforms.ToTensor()


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    """模拟社交平台再压缩：内存中编码再解码，不落盘。"""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class DegradedDataset(Dataset):
    """在 256×256 的尺度上施加退化，再转张量（保证与训练输入尺度一致）。"""

    def __init__(self, base: AIImageDataset, mode: str = "clean", param: Optional[float] = None):
        self.base = base
        self.mode = mode
        self.param = param

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        path, label = self.base.samples[index]
        with Image.open(path) as im:
            img = im.convert("RGB")
        img = RESIZE(img)
        if self.mode == "jpeg":
            img = jpeg_roundtrip(img, int(self.param))
        elif self.mode == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=float(self.param)))
        return TO_TENSOR(img), torch.tensor(float(label)), path


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    probs, labels = [], []
    for images, y, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
    return compute_metrics(np.concatenate(labels), np.concatenate(probs))


@torch.no_grad()
def measure_latency(model: nn.Module, device: torch.device, iters: int = 100) -> Dict[str, float]:
    """batch=1 单张推理耗时（含前向全流程：切块 / 高通 / 主干 / 分类头）。"""
    x = torch.randn(1, 3, 256, 256, device=device)
    model.eval()
    for _ in range(20):  # warmup
        model(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
    times = np.asarray(times)
    med = float(np.median(times))
    return {"latency_ms": med, "fps": 1000.0 / med, "latency_p95_ms": float(np.percentile(times, 95))}


def main() -> None:
    global RESIZE
    ap = argparse.ArgumentParser(description="退化鲁棒性与推理耗时评估（纯推理，不训练）")
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--models", default="all")
    ap.add_argument("--ckpt_suffix", default="", help="权重文件名后缀，如 _aug（读 {model}_aug_best.pth）")
    ap.add_argument("--csv_suffix", default="", help="输出 CSV 文件名后缀，避免覆盖已有结果")
    ap.add_argument("--quality", default="95,90,70,50", help="JPEG 质量因子，逗号分隔")
    ap.add_argument("--blur", default="1.0", help="高斯模糊 sigma；留空则不测")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    RESIZE = transforms.Resize(
        (args.image_size, args.image_size),
        interpolation=transforms.InterpolationMode.BILINEAR,
        antialias=True,
    )

    # 复用训练脚本的划分逻辑，保证用的是同一个测试集（seed 一致）
    _, datasets = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        seed=args.seed,
    )
    test_base = datasets["test"]
    print(f"[data] 测试集 {len(test_base)} 张")

    conditions: List[tuple] = [("clean", None, None)]
    for q in [int(x) for x in args.quality.split(",") if x.strip()]:
        conditions.append((f"jpeg{q}", "jpeg", q))
    if args.blur.strip():
        conditions.append((f"blur{args.blur}", "blur", float(args.blur)))

    if args.models.strip().lower() == "all":
        names = MODEL_NAMES
    else:
        names = [m.strip() for m in args.models.split(",") if m.strip()]

    rows, lat_rows = [], []
    for name in names:
        ckpt = out / "checkpoints" / f"{name}{args.ckpt_suffix}_best.pth"
        if not ckpt.exists():
            print(f"[skip] {name}: 找不到 {ckpt}")
            continue
        tag = f"{name}{args.ckpt_suffix}"
        model = build_model(name).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"[model] {tag} (最优 epoch {state.get('epoch')}, val_auc {state.get('val_auc'):.4f})")

        lat = measure_latency(model, device)
        lat_rows.append({"Model": tag, "Params(M)": round(count_params(model) / 1e6, 2), **lat})
        print(f"       单张耗时中位数 {lat['latency_ms']:.1f} ms ({lat['fps']:.1f} FPS)")

        for label, mode, param in conditions:
            ds = DegradedDataset(test_base, mode=mode, param=param)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
            m = evaluate(model, loader, device)
            rows.append({"Model": tag, "Condition": label, **{k: round(v, 4) for k, v in m.items()}})
            print(f"       {label:<9s} Acc {m['Accuracy']:.4f}  AUC {m['AUC']:.4f}")

        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out / f"robustness{args.csv_suffix}.csv", index=False, encoding="utf-8-sig")
    lat_df = pd.DataFrame(lat_rows)
    lat_df.to_csv(out / f"latency{args.csv_suffix}.csv", index=False, encoding="utf-8-sig")
    print("\n" + df.to_string(index=False))
    print("\n" + lat_df.to_string(index=False))

    # ---------------- 画图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
                         "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
    colors = {"BasicCNN": "#8c8c8c", "ResNet18Baseline": "#1f77b4", "TextureDiffNet": "#d62728",
              "OnlyRichNet": "#2ca02c", "OnlyPoorNet": "#ff7f0e"}
    xlabels = [c[0] for c in conditions]
    xs = np.arange(len(xlabels))
    tags = [f"{n}{args.ckpt_suffix}" for n in names]

    def base_name(tag: str) -> str:
        return tag[: -len(args.ckpt_suffix)] if args.ckpt_suffix else tag

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for metric, ax, title in (("Accuracy", axes[0], "Accuracy under degradation"),
                              ("AUC", axes[1], "ROC-AUC under degradation")):
        for name in tags:
            sub = df[df["Model"] == name]
            if sub.empty:
                continue
            vals = [sub[sub["Condition"] == lab][metric].values[0] if (sub["Condition"] == lab).any() else np.nan
                    for lab in xlabels]
            ax.plot(xs, vals, "-o", lw=2, ms=5, color=colors.get(base_name(name)), label=name)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, rotation=15)
        ax.set_xlabel("Degradation setting")
        ax.set_ylabel(metric)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.4, 1.01)
        ax.legend(fontsize=9, loc="lower left")
    fig.suptitle("Robustness to Social-Media Recompression and Blurring", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save = out / "figures" / "robustness_curves.png"
    fig.savefig(save, dpi=300)
    plt.close(fig)
    print(f"\n[figures] 已保存 {save}")


if __name__ == "__main__":
    main()
