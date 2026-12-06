# -*- coding: utf-8 -*-
"""tools/from_folders.py —— 把任意本地真假图目录整理成 data/raw/{real,fake}

适用场景
--------
- Kaggle 下载的 `140k Real and Fake Faces`（解压后是 real_vs_fake/real-vs-fake/train/{real,fake}）
- 任何已经下载好的、按文件夹分开真假的两类数据（目录名随意，脚本按关键词识别）

识别规则（取路径中第一个命中的目录名）
------------------------------------
real: real / nature / authentic / real_photo / real_images / 0 / 0_real
fake: fake / ai / ai_generated / generated / synthetic / artificial / aiartdata / 1 / 1_fake

用法
----
# 先干跑看识别结果（不写文件）
python tools/from_folders.py --src ./datasets/real_vs_fake --out data/raw --dry_run

# 正式整理：每类最多 8000 张，统一缩放到 256×256
python tools/from_folders.py --src ./datasets/real_vs_fake --out data/raw \
    --per_class 8000 --size 256

# 明确指定两个目录（跳过关键词识别）
python tools/from_folders.py --real_dir .../real --fake_dir .../fake --out data/raw --size 256
"""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = None

IMG_EXTS = {".jpg", ".jpeg", ".jpe", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}
REAL_KEYS = {"real", "nature", "authentic", "real_photo", "real_images", "real_photos", "0", "0_real"}
FAKE_KEYS = {"fake", "ai", "ai_generated", "ai-generated", "generated", "synthetic", "artificial",
             "aiartdata", "ai_art", "1", "1_fake"}


def classify(rel_parts: Tuple[str, ...]) -> Optional[int]:
    """按路径中的目录名判断 0=real / 1=fake / None=无法识别。"""
    for part in rel_parts[:-1]:          # 只看目录，不看文件名
        key = part.strip().lower()
        if key in REAL_KEYS:
            return 0
        if key in FAKE_KEYS:
            return 1
        if "fake" in key or "generated" in key or key.startswith("ai"):
            return 1
        if "real" in key or "nature" in key or "authentic" in key:
            return 0
    return None


def collect(root: Path) -> Tuple[Dict[int, List[Path]], Dict[str, int]]:
    found: Dict[int, List[Path]] = {0: [], 1: []}
    stat = {"命中": 0, "无法识别": 0, "非图片": 0}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            stat["非图片"] += 1
            continue
        label = classify(p.relative_to(root).parts)
        if label is None:
            stat["无法识别"] += 1
        else:
            found[label].append(p)
            stat["命中"] += 1
    return found, stat


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="任意目录 -> data/raw/{real,fake}")
    ap.add_argument("--src", help="数据集根目录（自动识别 real/fake 子目录）")
    ap.add_argument("--real_dir", help="直接指定真实图目录（与 --fake_dir 配用）")
    ap.add_argument("--fake_dir", help="直接指定生成图目录")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--per_class", type=int, default=8000, help="每类最多保留多少张")
    ap.add_argument("--size", type=int, default=0, help="统一缩放边长；0 = 不缩放")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run", action="store_true", help="只统计，不写文件")
    ap.add_argument("--copy", action="store_true", help="复制而不是硬链接（跨磁盘时必须加）")
    args = ap.parse_args()

    if args.real_dir and args.fake_dir:
        found = {0: sorted(Path(args.real_dir).rglob("*")), 1: sorted(Path(args.fake_dir).rglob("*"))}
        found = {k: [p for p in v if p.suffix.lower() in IMG_EXTS] for k, v in found.items()}
        stat = {"命中": sum(len(v) for v in found.values()), "无法识别": 0, "非图片": 0}
    elif args.src:
        found, stat = collect(Path(args.src))
    else:
        raise SystemExit("请给出 --src，或同时给出 --real_dir 和 --fake_dir")

    print(f"[扫描] 命中 {stat['命中']} 张（real {len(found[0])} / fake {len(found[1])}），"
          f"无法识别 {stat['无法识别']} 张，跳过非图片 {stat['非图片']} 个")
    if not found[0] or not found[1]:
        print("[错误] 某一类没有找到图片，请检查目录命名或改用 --real_dir/--fake_dir 显式指定")
        if args.dry_run:
            return
        raise SystemExit(1)

    rng = random.Random(args.seed)
    out = Path(args.out)
    plan: Dict[int, List[Path]] = {}
    for label, name in ((0, "real"), (1, "fake")):
        files = list(found[label])
        rng.shuffle(files)
        plan[label] = files[: args.per_class]
        print(f"[计划] {name}: 候选 {len(files)} 张 -> 保留 {len(plan[label])} 张")

    if args.dry_run:
        print("[dry_run] 未写入任何文件")
        return

    for name in ("real", "fake"):
        (out / name).mkdir(parents=True, exist_ok=True)

    seen_hashes = set()
    written = {0: 0, 1: 0}
    skipped_corrupt, skipped_dup = 0, 0

    for label, name in ((0, "real"), (1, "fake")):
        for src in plan[label]:
            try:
                with Image.open(src) as im:
                    im.verify()
                with Image.open(src) as im:
                    im = im.convert("RGB")
                    if args.size and im.size != (args.size, args.size):
                        im = im.resize((args.size, args.size), Image.LANCZOS)
                    dst = out / name / f"{name}_{written[label]:05d}.jpg"
                    im.save(dst, format="JPEG", quality=95, subsampling=0)
            except Exception:
                skipped_corrupt += 1
                continue
            h = md5_of(src)
            if h in seen_hashes:                      # 内容重复（换名同图）
                dst.unlink(missing_ok=True)
                skipped_dup += 1
                continue
            seen_hashes.add(h)
            written[label] += 1
            if written[label] % 1000 == 0:
                print(f"   {name}: {written[label]} 张 ...", flush=True)

    print("\n===== 整理完成 =====")
    print(f"real: {written[0]} 张 -> {out / 'real'}")
    print(f"fake: {written[1]} 张 -> {out / 'fake'}")
    print(f"过滤损坏图 {skipped_corrupt} 张，去重 {skipped_dup} 张")
    print("\n下一步：python dataset.py --data_dir " + str(out) + " --batch_size 8")


if __name__ == "__main__":
    main()
