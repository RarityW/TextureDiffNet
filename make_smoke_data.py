# -*- coding: utf-8 -*-
"""make_smoke_data.py —— 生成“冒烟测试”用的合成数据集

⚠️ 仅用于验证代码流程能跑通（ImageFolder 结构、划分、五个模型前向/反向、CSV 与出图），
   图像是程序合成的，**仅用于冒烟测试，不可用于正式 benchmark 结果**。

正式实验请把真实数据按如下结构放好：

    data/raw/
    ├── real/   # 真实照片（jpg/png/webp 均可）
    └── fake/   # AI 生成图像

用法：
    python make_smoke_data.py --out data/demo --num 100
    # 会生成 data/demo/real/*.jpg 与 data/demo/fake/*.jpg 各 num 张
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def make_real(rng: np.random.Generator, size: int = 256) -> Image.Image:
    """模拟“相机成像”：低频结构 + 细颗粒传感器噪声（高频成分保留较好）。"""
    low = rng.normal(0.5, 0.25, size=(size // 8, size // 8, 3)).astype(np.float32)
    base = Image.fromarray((np.clip(low, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    arr = np.asarray(base).astype(np.float32) / 255.0
    arr += rng.normal(0.0, 0.035, size=arr.shape).astype(np.float32)   # 传感器噪声
    arr = np.clip(arr, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))


def make_fake(rng: np.random.Generator, size: int = 256) -> Image.Image:
    """模拟“生成模型上采样”：极低分辨率特征图双线性放大，几乎无高频噪声，再压一次 JPEG。"""
    low = rng.normal(0.5, 0.2, size=(size // 32, size // 32, 3)).astype(np.float32)
    base = Image.fromarray((np.clip(low, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    base = base.filter(ImageFilter.GaussianBlur(radius=0.8))
    buf = io.BytesIO()
    base.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成冒烟测试用合成数据集")
    parser.add_argument("--out", type=str, default="data/demo", help="输出根目录")
    parser.add_argument("--num", type=int, default=100, help="每个类别生成多少张")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    root = Path(args.out)
    for cls in ("real", "fake"):
        (root / cls).mkdir(parents=True, exist_ok=True)

    for i in range(args.num):
        make_real(rng).save(root / "real" / f"real_{i:05d}.jpg", quality=95)
        make_fake(rng).save(root / "fake" / f"fake_{i:05d}.jpg", quality=95)
        if (i + 1) % 20 == 0:
            print(f"[smoke] 已生成 {i + 1}/{args.num} 组", flush=True)

    print(f"[smoke] 完成：{root}/real 与 {root}/fake 各 {args.num} 张（仅供流程测试）")


if __name__ == "__main__":
    main()
