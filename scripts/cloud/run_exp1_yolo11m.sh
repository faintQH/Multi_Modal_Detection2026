#!/usr/bin/env bash
# 实验 1：yolo11m（20.4M 参数）@ 960，验证"换更大骨干"是否有收益。
# 本地 8GB 显存跑不动（估算 14 小时、batch 只能开 2），24GB 上 batch 8 约 8 小时。
# 用法： bash scripts/cloud/run_exp1_yolo11m.sh [epochs] [batch]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/baseline:${PYTHONPATH:-}"

# 云上访问 GitHub 极慢：ultralytics 的 AMP 自检会去下 yolo26n.pt，卡住几小时。
# 这里直接跳过自检（AMP 训练照常开启），并预置一个本地文件兜底。
export MMD_SKIP_AMP_CHECK=1
mkdir -p runs
export YOLO_OFFLINE=0
[ -f yolo26n.pt ] || cp -f weights/yolo11s.pt yolo26n.pt

EPOCHS="${1:-55}"
BATCH="${2:-8}"

python - <<PY
import torch
p = torch.cuda.get_device_properties(0)
print("[info] GPU %s  %.1f GB" % (p.name, p.total_memory / 1024**3))
PY

python -m mmd.train \
  --cfg configs/yolo11m-mmdv2.yaml \
  --data data/work/mmd2026.yaml \
  --weights weights/yolo11m.pt \
  --name e6_m960 \
  --epochs "$EPOCHS" \
  --imgsz 960 \
  --batch "$BATCH" \
  --workers 4 \
  --cache disk \
  --no-plots \
  --patience 20 \
  2>&1 | tee runs/train_e6_m960.log

echo "[done] 若被平台中断，用下面的命令续跑："
echo "  MMD_SKIP_AMP_CHECK=1 PYTHONPATH=$ROOT/src:$ROOT/baseline python -m mmd.train --resume runs/train/e6_m960/weights/last.pt --imgsz 960 --batch $BATCH --workers 4 --cache disk --no-plots"
