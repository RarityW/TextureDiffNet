#!/usr/bin/env bash
# 并行下载 GenImage SD1.4 test 的 8 个 arrow 分片（hf-mirror 直连，不走代理）
#
# 为什么要并行：单连接实测只有 0.3~2 MB/s，7 路并发合计可达 10~16 MB/s。
# 用法：
#   bash tools/dl_genimage_sd14.sh                 # 默认下到 ./datasets/genimage_sd14_test
#   bash tools/dl_genimage_sd14.sh /path/to/dir    # 指定目录
#   nohup bash tools/dl_genimage_sd14.sh > dl.log 2>&1 &
set -u

DEST="${1:-./datasets/genimage_sd14_test}"
B="https://hf-mirror.com/datasets/nebula/GenImage-arrow/resolve/main/data/test/stable_diffusion_v_1_4"

mkdir -p "$DEST"
cd "$DEST" || exit 1
unset http_proxy https_proxy          # hf-mirror 是国内站点，走代理反而更慢

for f in dataset_info.json; do
    [ -s "$f" ] || curl -sLO "$B/$f"
done

for i in 0 1 2 3 4 5 6 7; do
    f=$(printf "data-%05d-of-00008.arrow" $i)
    if [ -s "$f" ]; then
        echo "skip $f ($(stat -c%s "$f") bytes)"
        continue
    fi
    (
        curl -sL --retry 8 --retry-delay 3 --max-time 2400 -o "$f" "$B/$f" \
            && echo "OK   $f $(stat -c%s "$f")" \
            || echo "FAIL $f"
    ) &
done
wait

echo "ALL_DONE $(date +%T)"
du -sh "$DEST"
