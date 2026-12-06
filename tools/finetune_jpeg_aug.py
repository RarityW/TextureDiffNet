# -*- coding: utf-8 -*-
"""tools/finetune_jpeg_aug.py —— 抗压缩增强训练（只训 TextureDiffNet）

动机：4.4 节的鲁棒性实验显示，原始 TextureDiffNet 在 JPEG QF=50 时准确率跌到 58.89%，
低于两个基线。本脚本在训练时以 50% 概率对输入施加随机 JPEG 再压缩（QF∈[50,95]），
其余超参数与主实验完全一致，训练后重新评测退化场景，验证"压缩增强"是否有效。

产物
----
    outputs/checkpoints/TextureDiffNet_aug_best.pth
    outputs/logs/train_jpeg_aug.log

用法
----
python tools/finetune_jpeg_aug.py --data_dir data/raw --epochs 20 --prob 0.5
"""

from __future__ import annotations

import argparse
import io
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import build_dataloaders  # noqa: E402
from models import build_model, count_params  # noqa: E402
from train_and_eval import compute_metrics, set_seed  # noqa: E402

BILINEAR = transforms.InterpolationMode.BILINEAR


class JpegAugDataset(Dataset):
    """在 256×256 尺度上随机施加 JPEG 再压缩，模拟社交平台传播退化。"""

    def __init__(self, base, prob: float = 0.5, qmin: int = 50, qmax: int = 95, size: int = 256):
        self.base = base
        self.prob = prob
        self.qmin, self.qmax = qmin, qmax
        self.resize = transforms.Resize((size, size), interpolation=BILINEAR, antialias=True)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        path, label = self.base.samples[index]
        with Image.open(path) as im:
            img = im.convert("RGB")
        img = self.resize(img)
        if random.random() < 0.5:                    # 训练集原有的水平翻转
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < self.prob:
            q = random.randint(self.qmin, self.qmax)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return transforms.ToTensor()(img), torch.tensor(float(label)), path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--model", default="TextureDiffNet")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--prob", type=float, default=0.5, help="施加 JPEG 压缩的概率")
    ap.add_argument("--qmin", type=int, default=50)
    ap.add_argument("--qmax", type=int, default=95)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    log_path = out / "logs" / "train_jpeg_aug.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    loaders, datasets = build_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers,
        image_size=256, seed=args.seed,
    )
    train_base = datasets["train"]
    aug_ds = JpegAugDataset(train_base, prob=args.prob, qmin=args.qmin, qmax=args.qmax)
    train_loader = DataLoader(aug_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False)

    model = build_model(args.model).to(device)
    log(f"[aug] 模型 {args.model}，参数量 {count_params(model):,}，JPEG 增强 prob={args.prob} QF∈[{args.qmin},{args.qmax}]")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_auc, best_ep = -1.0, -1
    ckpt = out / "checkpoints" / f"{args.model}_aug_best.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        bar = tqdm(train_loader, desc=f"E{epoch}/{args.epochs}", ncols=90, leave=False)
        for x, y, _ in bar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * y.size(0)
            correct += ((logits.detach() >= 0) == y).sum().item()
            seen += y.size(0)
        scheduler.step()

        val = evaluate_val(model, loaders["val"], criterion, device)
        log(f"[aug] epoch {epoch:>2d}/{args.epochs} | train loss {total_loss/seen:.4f} acc {correct/seen:.4f} "
            f"| val loss {val['loss']:.4f} acc {val['acc']:.4f} auc {val['auc']:.4f}")
        if val["auc"] > best_auc:
            best_auc, best_ep = val["auc"], epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auc": val["auc"],
                        "aug": {"prob": args.prob, "qmin": args.qmin, "qmax": args.qmax}}, ckpt)

    log(f"[aug] 完成，最优 epoch {best_ep}，val AUC {best_auc:.4f}，权重 {ckpt}")


@torch.no_grad()
def evaluate_val(model, loader, criterion, device):
    model.eval()
    probs, labels, loss_sum, n = [], [], 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True).float()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)
        loss_sum += loss.item() * y.size(0)
        n += y.size(0)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.cpu().numpy())
    m = compute_metrics(np.concatenate(labels), np.concatenate(probs))
    return {"loss": loss_sum / max(1, n), "acc": m["Accuracy"], "auc": m["AUC"]}


if __name__ == "__main__":
    main()
