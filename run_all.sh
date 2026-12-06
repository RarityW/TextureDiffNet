#!/usr/bin/env bash
# ============================================================================
# 一键运行：五个模型顺序训练 + 测试集评估 + 自动出图（300dpi）
#
#   用法：  bash run_all.sh
#   后台：  nohup bash run_all.sh > outputs/logs/nohup_run_all.log 2>&1 &
#
# 可用环境变量覆盖默认值：
#   PYTHON=/root/miniconda3/bin/python  DATA_DIR=data/raw  EPOCHS=20
#   BATCH_SIZE=32  MAX_SAMPLES=20000
# ============================================================================
set -euo pipefail

cd "$(dirname "$0")"

PY="${PYTHON:-/root/miniconda3/bin/python}"
DATA_DIR="${DATA_DIR:-data/raw}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-20000}"
LR="${LR:-1e-3}"
WORKERS="${WORKERS:-8}"

if [ ! -d "$DATA_DIR/real" ] || [ ! -d "$DATA_DIR/fake" ]; then
    echo "[错误] 未找到 ${DATA_DIR}/real 或 ${DATA_DIR}/fake，请先按 real/ + fake/ 结构准备数据" >&2
    exit 1
fi

mkdir -p outputs/logs
echo "================ 训练开始 $(date '+%F %T') ================"
echo "DATA_DIR=$DATA_DIR  EPOCHS=$EPOCHS  BATCH_SIZE=$BATCH_SIZE  MAX_SAMPLES=$MAX_SAMPLES"

"$PY" train_and_eval.py \
    --data_dir "$DATA_DIR" \
    --output_dir outputs \
    --models all \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --weight_decay 1e-4 \
    --num_workers "$WORKERS" \
    --max_samples "$MAX_SAMPLES" \
    --seed 42

echo "================ 全部完成 $(date '+%F %T') ================"
echo "结果目录： outputs/"
echo "  指标汇总： outputs/metrics_summary.csv"
echo "  结构表  ： outputs/model_summary.txt"
echo "  图表    ： outputs/figures/*.png"
