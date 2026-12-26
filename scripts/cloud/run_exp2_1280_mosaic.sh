#!/usr/bin/env bash
# 实验 2：yolo11s @ 1280 正方形 + 保留 Mosaic（本地 8GB 显存放不下；之前的 rect 1280 因
# ultralytics 强制关闭 Mosaic 而失败）。用来验证"分辨率上限到底在不在 960"。
# 用法： bash scripts/cloud/run_exp2_1280_mosaic.sh [epochs] [batch]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/baseline:${PYTHONPATH:-}"

# 跳过 AMP 自检（云端 GitHub 下载 yolo26n.pt 会卡几小时）
export MMD_SKIP_AMP_CHECK=1
mkdir -p runs
[ -f yolo26n.pt ] || cp -f weights/yolo11s.pt yolo26n.pt

EPOCHS="${1:-60}"
BATCH="${2:-6}"

python -m mmd.train \
  --cfg configs/yolo11s-mmdv2.yaml \
  --data data/work/mmd2026.yaml \
  --weights weights/yolo11s.pt \
  --name e7_s1280 \
  --epochs "$EPOCHS" \
  --imgsz 1280 \
  --batch "$BATCH" \
  --workers 4 \
  --cache disk \
  --no-plots \
  --patience 20 \
  2>&1 | tee runs/train_e7_s1280.log

echo "[done] 若被平台中断，用下面的命令续跑："
echo "  MMD_SKIP_AMP_CHECK=1 PYTHONPATH=$ROOT/src:$ROOT/baseline python -m mmd.train --resume runs/train/e7_s1280/weights/last.pt --imgsz 1280 --batch $BATCH --workers 4 --cache disk --no-plots"
