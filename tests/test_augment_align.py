"""增强-标签对齐性测试：确认训练时的几何/模态增强不会让标注框和图像内容错位。

做法：合成数据的红外图在目标位置有亮块，因此"框内红外均值 > 框外环带均值"应始终成立。
把整条训练增强链（mosaic / perspective / letterbox / 三模态抖动 / 模态 dropout）跑一遍，
逐样本检查该不变量；再用同样的检查做一个**反例**（故意平移框）验证该指标确实有区分度。

运行：python tests/test_augment_align.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "baseline") not in sys.path:
    sys.path.insert(0, str(ROOT / "baseline"))

from ultralytics.data.dataset import YOLO3ModalDataset  # noqa: E402


def _ir_contrast(img: np.ndarray, box_xywhn: np.ndarray) -> float:
    """归一化 cxcywh -> 框内红外均值 - 环带均值。img 为 HWC 7 通道 uint8。"""
    h, w = img.shape[:2]
    cx, cy, bw, bh = box_xywhn
    x1 = int(max(0, (cx - bw / 2) * w))
    x2 = int(min(w, (cx + bw / 2) * w))
    y1 = int(max(0, (cy - bh / 2) * h))
    y2 = int(min(h, (cy + bh / 2) * h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    ir = img[..., 3:6].mean(axis=2).astype(np.float32)
    inner = ir[y1:y2, x1:x2]
    my = max(2, int((y2 - y1) * 0.5))
    mx = max(2, int((x2 - x1) * 0.5))
    ring = ir[max(0, y1 - my): min(h, y2 + my), max(0, x1 - mx): min(w, x2 + mx)]
    return float(inner.mean() - ring.mean())


def main() -> int:
    data_yaml = ROOT / "data" / "hd" / "synth.yaml"
    if not data_yaml.is_file():
        print(f"跳过：找不到 {data_yaml}（先运行 python -m mmd.synth --out data\\hd）")
        return 0
    import yaml as _yaml

    cfg = _yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    cfg.setdefault(
        "mmd",
        {
            "augment": True,
            "jitter": {"ir_gain": 0.05, "ir_gamma": 0.05, "p": 1.0, "depth_quant": 0, "depth_hole": 0.0},
            "modality_dropout": {"p_rgb": 0.0, "p_ir": 0.0, "p_depth": 0.0},
        },
    )
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.cfg import DEFAULT_CFG_DICT

    hyp = IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, "mosaic": 1.0, "mixup": 0.0, "cutmix": 0.0,
                                     "scale": 0.5, "translate": 0.1, "fliplr": 0.5, "flipud": 0.0,
                                     "degrees": 0.0, "shear": 0.0, "perspective": 0.0,
                                     "copy_paste": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0})
    ds = YOLO3ModalDataset(
        img_path=str(ROOT / "data" / "hd" / "Train2000" / "visible"),
        data=cfg,
        imgsz=320,
        augment=True,
        hyp=hyp,
        rect=False,
        cache=False,
    )
    print(f"数据集样本数: {len(ds)}")

    pos, neg, checked = 0, 0, 0
    for i in range(min(len(ds), 12)):
        sample = ds[i]
        img = sample["img"].numpy().transpose(1, 2, 0)  # CHW -> HWC
        img = (img * 255.0).clip(0, 255).astype(np.uint8) if img.max() <= 1.5 else img.astype(np.uint8)
        bboxes = sample["bboxes"].numpy()
        if len(bboxes) == 0:
            continue
        for b in bboxes[:5]:
            c = _ir_contrast(img, b)
            checked += 1
            if c > 0:
                pos += 1
            # 反例：把框整体下移 40% 图高，应当大部分变成负对比
            bad = b.copy()
            bad[1] = (bad[1] + 0.4) % 1.0
            if _ir_contrast(img, bad) > 0:
                neg += 1

    print(f"对齐检查: {pos}/{checked} 个框内红外更亮（正例率 {pos / max(checked, 1):.2%}）")
    print(f"错位对照: {neg}/{checked} 个平移框仍是正（应显著低于正例率）")
    assert checked > 0, "没有可检查的框"
    assert pos / checked >= 0.6, f"增强后框与内容严重错位：仅 {pos}/{checked} 个正例"
    assert pos > neg, "对齐检查没有区分度，测试无效"
    print("PASS: 增强-标签对齐")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
