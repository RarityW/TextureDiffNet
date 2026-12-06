# -*- coding: utf-8 -*-
"""dataset.py —— AI 生成图像真伪检测：数据扫描、划分与 DataLoader 构建

数据组织（二分类文件夹结构）：

    data_dir/
    ├── real/   # 真实照片
    └── fake/   # AI 生成图像

设计要点
--------
1. 递归扫描 real/ fake/ 下的所有常见图片格式，逐张做完整性校验，自动过滤损坏文件；
2. 按 7 : 1.5 : 1.5 分层划分 train / val / test，固定随机种子（默认 42）保证可复现；
3. 支持 --max_samples 从大数据集中分层抽样（保持真假比例）；
4. 统一 Resize 到 256×256 RGB。**训练集只做水平翻转**，不做旋转 / 缩放裁剪 / 强插值增强，
   因为这些操作会破坏 GAN 指纹类的高频纹理信息（本课题的核心判据）。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# 遇到截断图片不要静默补全（补全会引入人为纹理），交给 is_valid_image 过滤
ImageFile.LOAD_TRUNCATED_IMAGES = False

IMG_EXTS = {".jpg", ".jpeg", ".jpe", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}
CLASS_NAMES = ("real", "fake")  # 索引 0 / 1


# ============================================================ 扫描与校验
def is_valid_image(path: Path, min_side: int = 32) -> bool:
    """校验图片能否被完整解码，且尺寸不过小。"""
    try:
        with Image.open(path) as im:
            im.verify()                      # 校验文件头与数据块完整性
        with Image.open(path) as im:
            w, h = im.size
            if w < min_side or h < min_side:
                return False
        return True
    except Exception:
        return False


def scan_dataset(
    data_dir: str, presample: Optional[int] = None, seed: int = 42
) -> List[Tuple[str, int]]:
    """扫描 real/ 与 fake/，返回 [(图片路径, 标签)] 列表。

    presample: 若设置且小于总文件数，先按类别比例随机抽这么多文件**再做完整性校验**，
               避免「只要 64 张图冒烟却要校验 3 万张图」的浪费（大目录下能省几十秒）。
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {root}")

    per_class: Dict[int, List[Path]] = {}
    for label, name in enumerate(CLASS_NAMES):
        cls_dir = root / name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"缺少类别子目录: {cls_dir}（应为 {root}/real 与 {root}/fake）")
        per_class[label] = sorted(p for p in cls_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)

    total_files = sum(len(v) for v in per_class.values())
    if presample and 0 < presample < total_files:
        rng = random.Random(seed)
        for label in per_class:
            n = max(1, int(round(presample * len(per_class[label]) / total_files)))
            per_class[label] = sorted(rng.sample(per_class[label], min(n, len(per_class[label]))))
        print(
            f"[data] 预抽样: {total_files} 个文件 -> 只校验其中 "
            f"{sum(len(v) for v in per_class.values())} 个",
            flush=True,
        )

    samples: List[Tuple[str, int]] = []
    for label, name in enumerate(CLASS_NAMES):
        files = per_class[label]
        kept, bad = 0, 0
        for p in files:
            if is_valid_image(p):
                samples.append((str(p), label))
                kept += 1
            else:
                bad += 1
        msg = f"[data] {name:<4s}: 扫描 {len(files):>7d} 张，保留 {kept:>7d} 张"
        if bad:
            msg += f"，过滤损坏/过小 {bad} 张"
        print(msg, flush=True)

    if not samples:
        raise RuntimeError(f"{root} 下没有可用图片，请检查目录结构")
    return samples


def limit_samples(
    samples: Sequence[Tuple[str, int]], max_samples: Optional[int], seed: int = 42
) -> List[Tuple[str, int]]:
    """从全量样本中分层抽样至 max_samples 张（保持真假比例与随机种子可复现）。"""
    samples = list(samples)
    if max_samples is None or max_samples <= 0 or max_samples >= len(samples):
        return samples

    rng = random.Random(seed)
    by_cls: Dict[int, List[Tuple[str, int]]] = {0: [], 1: []}
    for s in samples:
        by_cls[s[1]].append(s)

    total = len(samples)
    out: List[Tuple[str, int]] = []
    for label, items in by_cls.items():
        rng.shuffle(items)
        n = max(1, int(round(max_samples * len(items) / total)))
        out.extend(items[:n])
    rng.shuffle(out)
    print(f"[data] 分层抽样: {total} -> {len(out)} 张 (seed={seed})", flush=True)
    return out


def split_samples(
    samples: Sequence[Tuple[str, int]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, int]]]:
    """按 7 : 1.5 : 1.5 分层划分，返回 {'train','val','test'} 三个样本列表。"""
    from sklearn.model_selection import train_test_split

    samples = list(samples)
    paths = [s[0] for s in samples]
    labels = [int(s[1]) for s in samples]

    counts = np.bincount(np.asarray(labels), minlength=2)
    # 样本太少或某类不足 5 张时退化为普通随机划分，避免 stratify 报错
    stratify_ok = counts.min() >= 5 and len(samples) >= 40

    tr_val_p, test_p, tr_val_y, test_y = train_test_split(
        paths,
        labels,
        test_size=test_ratio,
        random_state=seed,
        shuffle=True,
        stratify=labels if stratify_ok else None,
    )
    # 验证集占「全体」val_ratio，此处换算成占「train+val」的比例
    val_relative = val_ratio / max(1e-8, 1.0 - test_ratio)
    train_p, val_p, train_y, val_y = train_test_split(
        tr_val_p,
        tr_val_y,
        test_size=val_relative,
        random_state=seed,
        shuffle=True,
        stratify=tr_val_y if stratify_ok else None,
    )

    parts = {
        "train": list(zip(train_p, train_y)),
        "val": list(zip(val_p, val_y)),
        "test": list(zip(test_p, test_y)),
    }
    for name in ("train", "val", "test"):
        ys = np.asarray([y for _, y in parts[name]])
        n_real = int((ys == 0).sum())
        n_fake = int((ys == 1).sum())
        print(
            f"[data] {name:<5s}: 共 {len(ys):>6d} 张  (real {n_real:>6d} / fake {n_fake:>6d})",
            flush=True,
        )
    return parts


# ============================================================ 图像变换
def build_transforms(image_size: int = 256, train: bool = True):
    """训练集仅加水平翻转；验证/测试集不做任何随机增强。"""
    ops = []
    try:
        ops.append(
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
    except TypeError:  # 兼容老版本 torchvision（无 antialias 参数）
        ops.append(transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR))
    if train:
        # 水平翻转是像素级重排，不会引入插值伪影，不破坏高频纹理
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.append(transforms.ToTensor())  # HWC uint8 [0,255] -> CHW float [0,1]
    return transforms.Compose(ops)


# ============================================================ Dataset
class AIImageDataset(Dataset):
    """返回 (图像张量, 标签 float, 图片路径)。"""

    def __init__(self, samples: Sequence[Tuple[str, int]], transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as im:
                img = im.convert("RGB")
        except Exception:
            # 理论上扫描阶段已过滤，这里只做兜底，避免训练中断
            img = Image.new("RGB", (256, 256), (0, 0, 0))
        if self.transform is not None:
            x = self.transform(img)
        else:
            x = transforms.ToTensor()(img)
        return x, torch.tensor(float(label)), path


# ============================================================ DataLoader
def build_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 256,
    max_samples: Optional[int] = None,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    pin_memory: Optional[bool] = None,
) -> Tuple[Dict[str, DataLoader], Dict[str, AIImageDataset]]:
    """一站式构建三个 DataLoader（顺序：train / val / test）。"""
    samples = scan_dataset(data_dir, presample=max_samples, seed=seed)
    samples = limit_samples(samples, max_samples, seed)
    parts = split_samples(samples, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    datasets = {
        name: AIImageDataset(parts[name], build_transforms(image_size, train=(name == "train")))
        for name in ("train", "val", "test")
    }

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    loaders = {}
    for name in ("train", "val", "test"):
        loaders[name] = DataLoader(
            datasets[name],
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=(num_workers > 0),
            prefetch_factor=(2 if num_workers > 0 else None),
        )
    return loaders, datasets


if __name__ == "__main__":
    # 单独运行该文件可检查数据划分是否正确：
    #   python dataset.py --data_dir data/raw --max_samples 2000
    import argparse

    parser = argparse.ArgumentParser(description="检查数据集扫描与划分")
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    loaders, _ = build_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
    )
    xb, yb, pb = next(iter(loaders["train"]))
    print(f"[check] batch 张量: {tuple(xb.shape)} {xb.dtype}, 值域 [{xb.min():.3f}, {xb.max():.3f}]")
    print(f"[check] 标签: {yb.tolist()}")
    print(f"[check] 首个样本路径: {pb[0]}")
