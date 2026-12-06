# -*- coding: utf-8 -*-
"""tools/cross_generator_eval.py —— 跨生成器泛化测试（纯推理，不训练）

思路：模型全部在 SD v1.4（`sd14-test`）上训练，这里直接拿 **SD v1.5** 的测试包
（另一批 ImageNet 真实图 + Stable Diffusion v1.5 生成图）做零样本测试，
衡量"换一个生成模型后还能不能认出来"。

用法
----
python tools/cross_generator_eval.py \
    --data_dir data/gen_sd15 --output_dir outputs --in_domain outputs/metrics_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import AIImageDataset, build_transforms, scan_dataset  # noqa: E402
from models import MODEL_NAMES, build_model, count_params  # noqa: E402
from train_and_eval import compute_metrics  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, device) -> Dict[str, float]:
    model.eval()
    probs, labels = [], []
    for images, y, _ in loader:
        images = images.to(device, non_blocking=True)
        probs.append(torch.sigmoid(model(images).float()).cpu().numpy())
        labels.append(y.numpy())
    return compute_metrics(np.concatenate(labels), np.concatenate(probs))


def main() -> None:
    ap = argparse.ArgumentParser(description="跨生成器零样本泛化测试")
    ap.add_argument("--data_dir", required=True, help="含 real/ 与 fake/ 的目录（如 data/gen_sd15）")
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--models", default="all")
    ap.add_argument("--in_domain", default="outputs/metrics_summary.csv", help="同域结果，用于算掉点")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--image_size", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    tf = build_transforms(args.image_size, train=False)

    samples = scan_dataset(args.data_dir)
    ds = AIImageDataset(samples, tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    print(f"[data] 跨域测试集: {len(ds)} 张（real/fake 各半）")

    names = MODEL_NAMES if args.models.strip().lower() == "all" else [m.strip() for m in args.models.split(",")]
    rows: List[dict] = []
    for name in names:
        ckpt = out / "checkpoints" / f"{name}_best.pth"
        if not ckpt.exists():
            print(f"[skip] 缺少 {ckpt}")
            continue
        model = build_model(name).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
        m = evaluate(model, loader, device)
        rows.append({"Model": name, "Params(M)": round(count_params(model) / 1e6, 2),
                     **{k: round(v, 4) for k, v in m.items()}})
        print(f"[{name}] Acc {m['Accuracy']:.4f}  AUC {m['AUC']:.4f}")
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out / "cross_generator.csv", index=False, encoding="utf-8-sig")

    # 与同域结果对比，算掉点
    in_domain_path = Path(args.in_domain)
    if in_domain_path.exists():
        same = pd.read_csv(in_domain_path)
        merged = df.merge(same[["Model", "Accuracy", "AUC"]], on="Model", how="left",
                          suffixes=("", "_in"))
        merged["Acc_drop"] = (merged["Accuracy"] - merged["Accuracy_in"]).round(4)
        merged["AUC_drop"] = (merged["AUC"] - merged["AUC_in"]).round(4)
        merged.to_csv(out / "cross_generator_with_drop.csv", index=False, encoding="utf-8-sig")
        print("\n" + merged[["Model", "Accuracy_in", "Accuracy", "Acc_drop",
                             "AUC_in", "AUC", "AUC_drop"]].to_string(index=False))
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
