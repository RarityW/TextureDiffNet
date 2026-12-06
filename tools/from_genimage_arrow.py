# -*- coding: utf-8 -*-
"""tools/from_genimage_arrow.py —— 把 GenImage（arrow 镜像）导出成 data/raw/{real,fake}

数据源：HuggingFace `nebula/GenImage-arrow`（GenImage 官方数据集的 arrow 重打包，**无需登录**）
    https://huggingface.co/datasets/nebula/GenImage-arrow

结构说明
--------
- 每个生成器一个数据包：`sd14-test`、`sd15-test`、`adm-test`、`biggan-test`、
  `glide-test`、`midjourney-test`、`vqdm-test`、`wukong-test`
- `*-test` 包：SD1.4 为 12000 张（6000 真 + 6000 假），SD1.5 为 16000 张，原图 **512×512 PNG**
- arrow 每行：image_path / image(binary) / label(0=real, 1=fake) / generator

用法
----
# 1) 先只下载一个分片（~140MB）验证流程
python tools/from_genimage_arrow.py --arrow_dir ./datasets/genimage_sd14_test \
    --out data/raw --per_class 150

# 2) 全量 8 个分片导出（每个类别随机抽 6000 张）
python tools/from_genimage_arrow.py --arrow_dir ./datasets/genimage_sd14_test \
    --out data/raw --per_class 6000
"""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path
from typing import List, Tuple

import pyarrow.ipc as ipc
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # 避免超大图触发 DecompressionBomb 警告


class Reservoir:
    """按类别做蓄水池抽样，内存里只留压缩后的 JPEG 字节。"""

    def __init__(self, cap: int, seed: int):
        self.cap = cap
        self.items: List[Tuple[bytes, str]] = []
        self.seen = 0
        self.rng = random.Random(seed)

    def add(self, item: Tuple[bytes, str]) -> None:
        self.seen += 1
        if len(self.items) < self.cap:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.cap:
                self.items[j] = item


def read_arrow(path: Path):
    try:
        return ipc.open_stream(str(path)).read_all()
    except Exception:
        return ipc.open_file(str(path)).read_all()


def to_jpeg_bytes(raw: bytes, size: int, quality: int = 95) -> bytes:
    im = Image.open(io.BytesIO(raw))
    im.load()
    if im.mode != "RGB":
        im = im.convert("RGB")
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description="GenImage arrow -> data/raw/{real,fake}")
    ap.add_argument("--arrow_dir", required=True, help="存放 *.arrow 分片的目录")
    ap.add_argument("--out", default="data/raw", help="输出根目录（会生成 real/ 与 fake/）")
    ap.add_argument("--per_class", type=int, default=6000, help="每个类别抽多少张")
    ap.add_argument("--size", type=int, default=0,
                    help="导出时统一缩放到的边长；0 = 保留原图（默认 512×512）")
    ap.add_argument("--quality", type=int, default=95, help="JPEG 质量")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    shards = sorted(Path(args.arrow_dir).glob("*.arrow"))
    if not shards:
        raise SystemExit(f"{args.arrow_dir} 下没有 .arrow 分片，请先下载")

    out = Path(args.out)
    (out / "real").mkdir(parents=True, exist_ok=True)
    (out / "fake").mkdir(parents=True, exist_ok=True)

    res = {0: Reservoir(args.per_class, args.seed), 1: Reservoir(args.per_class, args.seed + 1)}
    total_rows, bad = 0, 0

    for shard in shards:
        print(f"[read] {shard.name} ...", flush=True)
        try:
            table = read_arrow(shard)
        except Exception as exc:
            print(f"       [skip] 读取失败（可能仍在下载 / 文件不完整）：{exc}", flush=True)
            continue
        cols = table.column_names
        if "image" not in cols or "label" not in cols:
            raise SystemExit(f"分片字段异常: {cols}")
        images = table.column("image").to_pylist()
        labels = table.column("label").to_pylist()
        paths = table.column("image_path").to_pylist() if "image_path" in cols else [""] * len(images)

        for raw, label, p in zip(images, labels, paths):
            total_rows += 1
            if raw is None or label not in (0, 1):
                bad += 1
                continue
            try:
                res[label].add((to_jpeg_bytes(raw, args.size, args.quality), p))
            except Exception:
                bad += 1
        print(f"       累计 {total_rows} 行，real={res[0].seen} fake={res[1].seen}，坏图 {bad}", flush=True)

    counts = {}
    for label, name in ((0, "real"), (1, "fake")):
        items = res[label].items
        for i, (data, _) in enumerate(items):
            (out / name / f"{name}_{i:05d}.jpg").write_bytes(data)
        counts[name] = len(items)

    print("\n===== 导出完成 =====")
    print(f"源分片      : {len(shards)} 个，共 {total_rows} 行，跳过坏图 {bad} 张")
    print(f"real (label=0): {counts['real']} 张 -> {out / 'real'}")
    print(f"fake (label=1): {counts['fake']} 张 -> {out / 'fake'}")
    if counts["real"] == 0 or counts["fake"] == 0:
        print("[警告] 某一类为 0：说明下载的分片只覆盖了一个类别，请下载全部分片后再导出")

    # 抽查 5 张确认可读
    sample = sorted((out / "real").glob("*.jpg"))[:3] + sorted((out / "fake").glob("*.jpg"))[:3]
    for p in sample[:5]:
        with Image.open(p) as im:
            print(f"  抽查 {p.name}: {im.size} {im.mode}")


if __name__ == "__main__":
    main()
