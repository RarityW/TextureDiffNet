# -*- coding: utf-8 -*-
"""train_and_eval.py —— 五个模型的顺序训练、测试与结果导出

用法示例
--------
# 0) 冒烟测试（64 张图 / 1 个 epoch / 5 个模型，约 30 秒验证全流程无 Bug）
python train_and_eval.py --data_dir data/raw --fast_test

# 1) 正式训练（默认 5 个模型全跑）
nohup python train_and_eval.py --data_dir data/raw --epochs 20 --batch_size 32 \\
      --lr 1e-3 --max_samples 20000 > outputs/logs/nohup.log 2>&1 &

产物（全部落在 outputs/ 下）
---------------------------
    outputs/metrics_summary.csv          # 5 个模型测试集指标汇总
    outputs/model_summary.txt            # TextureDiffNet 逐层结构与参数量
    outputs/history/<model>.json         # 每个 epoch 的 loss / acc / auc
    outputs/preds/<model>_test_preds.npz # 测试集概率、标签、图片路径
    outputs/checkpoints/<model>_best.pth # 验证集 AUC 最优权重
    outputs/logs/train.log               # 训练日志
    outputs/figures/*.png                # 由 visualize.py 生成（300dpi）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import build_dataloaders
from models import MODEL_NAMES, build_model, count_params

# ------------------------------------------------------------------ 工具


def set_seed(seed: int = 42) -> None:
    """固定所有随机源，保证划分、初始化、数据增强可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = True     # 固定输入尺寸时更快
    torch.backends.cudnn.deterministic = False


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """由概率与真实标签计算 Accuracy / Precision / Recall / F1 / AUC。"""
    labels = np.asarray(labels).astype(int).ravel()
    probs = np.asarray(probs).astype(float).ravel()
    preds = (probs >= threshold).astype(int)

    is_binary = len(np.unique(labels)) > 1
    return {
        "Accuracy": float(accuracy_score(labels, preds)),
        "Precision": float(precision_score(labels, preds, zero_division=0)),
        "Recall": float(recall_score(labels, preds, zero_division=0)),
        "F1": float(f1_score(labels, preds, zero_division=0)),
        "AUC": float(roc_auc_score(labels, probs)) if is_binary else float("nan"),
    }


# ------------------------------------------------------------------ 训练 / 验证


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
    desc: str,
    log_every: int = 50,
) -> Tuple[float, float]:
    """训练一个 epoch，返回 (平均 loss, 平均 accuracy)。"""
    model.train()
    total_loss, total_correct, total_num = 0.0, 0, 0
    bar = tqdm(loader, desc=desc, ncols=100, leave=False)
    for step, (images, labels, _) in enumerate(bar, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        batch = labels.size(0)
        total_loss += loss.item() * batch
        total_correct += ((logits.detach() >= 0.0).float() == labels).sum().item()
        total_num += batch

        if step % log_every == 0 or step == len(loader):
            bar.set_postfix(
                loss=f"{total_loss / max(1, total_num):.4f}",
                acc=f"{total_correct / max(1, total_num):.4f}",
            )
    return total_loss / max(1, total_num), total_correct / max(1, total_num)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
    desc: str = "eval",
) -> Dict[str, object]:
    """在 val/test 上评估，返回 loss、acc、auc、概率、标签与路径。"""
    model.eval()
    total_loss, total_num = 0.0, 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_paths: List[str] = []

    for images, labels, paths in tqdm(loader, desc=desc, ncols=100, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(images)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits.float())
        batch = labels.size(0)
        total_loss += loss.item() * batch
        total_num += batch
        all_probs.append(probs.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_paths.extend(list(paths))

    probs_arr = np.concatenate(all_probs) if all_probs else np.array([])
    labels_arr = np.concatenate(all_labels) if all_labels else np.array([])
    metrics = compute_metrics(labels_arr, probs_arr) if len(labels_arr) else {"Accuracy": float("nan")}
    return {
        "loss": total_loss / max(1, total_num),
        "acc": metrics.get("Accuracy", float("nan")),
        "auc": metrics.get("AUC", float("nan")),
        "probs": probs_arr,
        "labels": labels_arr,
        "paths": all_paths,
        "metrics": metrics,
    }


# ------------------------------------------------------------------ 模型信息导出


def dump_model_summary(model: nn.Module, path: Path, image_size: int = 256, batch_size: int = 1) -> None:
    """用 torchinfo 导出逐层结构（架构表直接可用），失败时退化为手工列表。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("=" * 100)
    lines.append("TextureDiffNet 逐层结构（torchinfo.summary）")
    lines.append("输入: (batch, 3, %d, %d)；注意 HighPassResidual 为固定权重高通层，" % (image_size, image_size))
    lines.append("参数以 buffer 注册（Param # 显示 --），不参与反向传播、不计入可训练参数量。")
    lines.append("=" * 100)

    try:
        from torchinfo import summary as ti_summary

        stat = ti_summary(
            model,
            input_size=(batch_size, 3, image_size, image_size),
            depth=4,
            verbose=0,
            col_names=("input_size", "output_size", "num_params", "kernel_size"),
        )
        lines.append(str(stat))
    except Exception as exc:  # pragma: no cover - 仅在缺依赖时触发
        lines.append(f"[warn] torchinfo 调用失败({exc})，退化为手工层表：")
        lines.append(f"{'层名':<45s}{'类型':<22s}{'可训练参数':>12s}")
        lines.append("-" * 100)
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:
                n = sum(p.numel() for p in module.parameters(recurse=False) if p.requires_grad)
                lines.append(f"{name:<45s}{module.__class__.__name__:<22s}{n:>12,d}")

    lines.append("")
    lines.append("=" * 100)
    lines.append("全部模型参数量对比")
    lines.append("=" * 100)
    lines.append(f"{'Model':<20s}{'Trainable Params':>18s}{'Params(M)':>12s}")
    lines.append("-" * 100)
    for name in MODEL_NAMES:
        m = build_model(name)
        n = count_params(m)
        lines.append(f"{name:<20s}{n:>18,d}{n / 1e6:>12.2f}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ 主流程


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI 生成图像真伪检测 —— 五模型训练与评估")
    p.add_argument("--data_dir", type=str, default="data/raw", help="包含 real/ 与 fake/ 的数据根目录")
    p.add_argument("--output_dir", type=str, default=None,
                   help="结果输出目录（默认正式跑为 outputs/，--fast_test 为 outputs/smoke/）")
    p.add_argument("--models", type=str, default="all",
                   help="逗号分隔的模型名，或 all。可选：" + ",".join(MODEL_NAMES))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--max_samples", type=int, default=None, help="总样本数上限（分层抽样）")
    p.add_argument("--patch_size", type=int, default=32)
    p.add_argument("--num_patches", type=int, default=16)
    p.add_argument("--backbone_width", type=int, default=32, help="轻量 ResNet-18 主干通道基数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true", help="关闭混合精度")
    p.add_argument("--fast_test", action="store_true", help="冒烟测试：64 张图 / 1 epoch / 5 个模型")
    p.add_argument("--no_figures", action="store_true", help="训练结束后不自动出图")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    # ---------------- 冒烟测试覆盖参数 ----------------
    if args.fast_test:
        args.epochs = 1
        args.max_samples = 64
        args.batch_size = 8
        args.num_workers = 0
        args.models = "all"
        print("[fast_test] 冒烟模式：epochs=1, max_samples=64, batch_size=8, num_workers=0")

    # 冒烟测试默认写到 outputs/smoke，避免覆盖正式实验的结果
    if args.output_dir is None:
        args.output_dir = "outputs/smoke" if args.fast_test else "outputs"

    set_seed(args.seed)
    # 冒烟模式关掉 cudnn 自动调优（否则每个模型首次卷积要花 ~10s 搜索算法）
    torch.backends.cudnn.benchmark = not args.fast_test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp) and device.type == "cuda"

    out_dir = Path(args.output_dir)
    for sub in ("checkpoints", "logs", "figures", "history", "preds"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "logs" / "train.log")

    logger.info("=" * 80)
    logger.info(f"设备: {device} | AMP: {amp} | torch: {torch.__version__}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"参数: {vars(args)}")

    # ---------------- 数据 ----------------
    t0 = time.time()
    loaders, datasets = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    for name in ("train", "val", "test"):
        logger.info(f"{name}: {len(datasets[name])} 张, {len(loaders[name])} 个 batch")
    logger.info(f"数据准备耗时 {time.time() - t0:.1f}s")

    # ---------------- 待训练模型 ----------------
    if args.models.strip().lower() == "all":
        model_names = MODEL_NAMES
    else:
        model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in model_names if m not in MODEL_NAMES]
    if unknown:
        raise ValueError(f"未知模型: {unknown}，可选 {MODEL_NAMES}")

    criterion = nn.BCEWithLogitsLoss()
    rows: List[Dict[str, object]] = []
    all_metrics: Dict[str, Dict[str, float]] = {}

    for name in model_names:
        logger.info("-" * 80)
        logger.info(f"开始训练模型: {name}")
        model = build_model(
            name,
            patch_size=args.patch_size,
            num_patches=args.num_patches,
            backbone_width=args.backbone_width,
        ).to(device)
        n_params = count_params(model)
        logger.info(f"{name} 可训练参数量: {n_params:,} ({n_params / 1e6:.2f}M)")

        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": [], "lr": []
        }
        best_auc, best_epoch = -1.0, -1
        ckpt_path = out_dir / "checkpoints" / f"{name}_best.pth"

        for epoch in range(1, args.epochs + 1):
            t_epoch = time.time()
            train_loss, train_acc = train_one_epoch(
                model, loaders["train"], optimizer, scaler, criterion, device, amp,
                desc=f"{name} E{epoch}/{args.epochs} [train]",
            )
            val = evaluate(
                model, loaders["val"], criterion, device, amp,
                desc=f"{name} E{epoch}/{args.epochs} [val]",
            )
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val["loss"])
            history["val_acc"].append(val["acc"])
            history["val_auc"].append(val["auc"])
            history["lr"].append(optimizer.param_groups[0]["lr"])

            # 以验证集 AUC 为主指标选最优权重；AUC 无效时退回验证集 loss
            score = val["auc"] if np.isfinite(val["auc"]) else -val["loss"]
            if score > best_auc:
                best_auc = float(score)
                best_epoch = epoch
                torch.save(
                    {"model": model.state_dict(), "args": vars(args), "epoch": epoch,
                     "val_auc": val["auc"], "val_acc": val["acc"]},
                    ckpt_path,
                )

            logger.info(
                f"[{name}] epoch {epoch:>3d}/{args.epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val['loss']:.4f} acc {val['acc']:.4f} auc {val['auc']:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {time.time() - t_epoch:.1f}s"
            )

        # ---------------- 载入最优权重，测试集评估 ----------------
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            logger.info(f"[{name}] 载入最优权重 (epoch {state.get('epoch')}, val_auc {state.get('val_auc'):.4f})")

        test = evaluate(model, loaders["test"], criterion, device, amp, desc=f"{name} [test]")
        metrics = test["metrics"]
        all_metrics[name] = metrics

        logger.info(
            f"[{name}] 测试集 | Acc {metrics['Accuracy']:.4f} | Prec {metrics['Precision']:.4f} | "
            f"Rec {metrics['Recall']:.4f} | F1 {metrics['F1']:.4f} | AUC {metrics['AUC']:.4f}"
        )

        rows.append({
            "Model": name,
            "Accuracy": round(metrics["Accuracy"], 4),
            "Precision": round(metrics["Precision"], 4),
            "Recall": round(metrics["Recall"], 4),
            "F1": round(metrics["F1"], 4),
            "AUC": round(metrics["AUC"], 4),
            "Params(M)": round(n_params / 1e6, 2),
            "BestEpoch": best_epoch,
        })

        # 保存曲线数据与测试集预测，供 visualize.py 使用
        (out_dir / "history" / f"{name}.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        np.savez(
            out_dir / "preds" / f"{name}_test_preds.npz",
            probs=test["probs"],
            labels=test["labels"],
            paths=np.array(test["paths"], dtype=str),
        )

        del model
        torch.cuda.empty_cache()

    # ---------------- 汇总导出 ----------------
    df = pd.DataFrame(rows)
    csv_path = out_dir / "metrics_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    logger.info(f"指标汇总已保存: {csv_path}")
    logger.info("\n" + df.to_string(index=False))

    # 模型结构表（仅 TextureDiffNet 详细展开）
    try:
        ref_model = build_model("TextureDiffNet", patch_size=args.patch_size,
                                num_patches=args.num_patches, backbone_width=args.backbone_width)
        dump_model_summary(ref_model, out_dir / "model_summary.txt", image_size=args.image_size)
        logger.info(f"模型结构表已保存: {out_dir / 'model_summary.txt'}")
    except Exception as exc:  # 结构导出失败不影响训练结果
        logger.warning(f"model_summary 导出失败: {exc}")

    # ---------------- 自动出图 ----------------
    if not args.no_figures:
        try:
            import visualize

            logger.info("开始生成评估图表 ...")
            visualize.make_all_figures(str(out_dir))
            logger.info(f"全部图表已生成: {out_dir / 'figures'}")
        except Exception as exc:
            logger.warning(f"自动出图失败（可稍后单独运行 visualize.py）: {exc}")

    logger.info("全部完成。")


if __name__ == "__main__":
    main()
