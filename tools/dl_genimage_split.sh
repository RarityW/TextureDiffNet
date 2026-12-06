#!/usr/bin/env bash
# 通用并行下载：GenImage arrow 镜像里任意一个生成器分片包
#
# 用法：
#   bash tools/dl_genimage_split.sh stable_diffusion_v_1_5 10 ./datasets/genimage_sd15_test
#   bash tools/dl_genimage_split.sh midjourney            19 ./datasets/genimage_mj_test
#
# 参数：<子目录名> <分片数> <目标目录>
set -u

SUB="${1:?子目录名，如 stable_diffusion_v_1_5}"
N="${2:?分片总数，如 10}"
DEST="${3:-./datasets/$(basename "$SUB")_test}"
N=$((N))

REPO="datasets/nebula/GenImage-arrow/resolve/main/data/test/$SUB"
BASE="https://hf-mirror.com/$REPO"

mkdir -p "$DEST" && cd "$DEST" || exit 1
unset http_proxy https_proxy

echo "目标: $DEST"
echo "分片: $N 个, 源: $BASE"

for i in $(seq 0 $((N - 1))); do
    f=$(printf "data-%05d-of-%05d.arrow" "$i" "$N")
    if [ -s "$f" ]; then
        echo "skip $f ($(stat -c%s "$f") bytes)"
        continue
    fi
    (
        curl -sL --retry 8 --retry-delay 3 --max-time 3600 -o "$f" "$BASE/$f" \
            && echo "OK   $f $(stat -c%s "$f")" \
            || echo "FAIL $f"
    ) &
done
wait

echo "ALL_DONE $(date +%T)"
du -sh "$DEST"
