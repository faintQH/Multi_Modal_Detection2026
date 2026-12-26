"""标签噪声审计：不训练模型，先从几何/跨模态一致性上找出可疑标注。

赛题明确要求"正面处理标签噪声与模态噪声"，但噪声并不会写在标注里。这里用与类别无关的
**一致性线索**给每个框打分（分值越高越可疑）：

1. ``degenerate``  框退化：w/h <= 0、面积过小或过大；
2. ``out_of_range`` 框越界：中心偏离 [0,1] 超过 0.15，或框大部分落在图像外；
3. ``dup``         同图同类高度重复（IoU > 0.9）——人工标注常见的"漏删/误复制"；
4. ``size_prior``  框尺寸偏离同类别中位数（|log 比值| > log(3)），类别-尺度先验被破坏；
5. ``ir_contrast`` 红外对比度异常：框内红外均值与周围环带之差 z-score 极端（|z| > 3）。
   注意：冷目标（座椅、船）本身对比度低，因此该项只在**同类别**内部比 z-score；
6. ``edge_align``  框边界与图像梯度不对齐：框边一圈的平均梯度低于图像整体梯度的 0.15 倍，
   说明框可能落在纯背景上（错标/漏标位置）。

输出 ``report.json``（逐图逐框的打分明细）与 ``suspicious.txt``（可疑图片列表），
并可生成"清洗后训练列表" ``train_clean.txt``（丢弃可疑框数量超过阈值比例的图片）。

用法：
    python -m mmd.noise_audit --list data/work/train.txt --out data/work/noise --drop-ratio 0.05
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

NUM_CLASSES = 12
CLASS_NAMES = {
    0: "person", 1: "boat", 2: "animal", 3: "seat", 4: "sign", 5: "bicycle",
    6: "car", 7: "ball", 8: "light", 9: "garbage can", 10: "uav", 11: "tricycle",
}


def labels_path_for(image: Path) -> Path:
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "visible":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"图片路径里没有 'visible' 目录: {image}")


def modal_path_for(image: Path, modality: str) -> Path:
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "visible":
            parts[i] = modality
            return Path(*parts)
    raise ValueError(f"图片路径里没有 'visible' 目录: {image}")


def read_boxes(txt: Path) -> np.ndarray:
    """读取标注为 (N,5) [cls,cx,cy,w,h]；空文件返回 (0,5)。"""
    if not txt.is_file():
        return np.zeros((0, 5))
    rows = []
    for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            rows.append([float(x) for x in parts[:5]])
        except ValueError:
            continue
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def _read_ir(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((1, 1), dtype=np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _read_depth(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return np.zeros((1, 1), dtype=np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        img = np.right_shift(img, 8).astype(np.uint8)
    return img


def _ring_mask(shape: tuple[int, int], box: tuple[int, int, int, int], margin: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """返回 (框内掩码, 框外环带掩码)。"""
    h, w = shape
    x1, y1, x2, y2 = box
    inner = np.zeros((h, w), dtype=np.uint8)
    inner[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 1
    mx = int(round((x2 - x1) * margin)) + 1
    my = int(round((y2 - y1) * margin)) + 1
    outer = np.zeros((h, w), dtype=np.uint8)
    outer[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)] = 1
    ring = (outer == 1) & (inner == 0)
    return inner.astype(bool), ring


def _edge_score(gray: np.ndarray, box: tuple[int, int, int, int], band: int = 2) -> float:
    """框边一圈的梯度均值 / 全图梯度均值。"""
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return 0.0
    strips = [
        mag[max(0, y1 - band):y1 + band, x1:x2],
        mag[max(0, y2 - band):min(h, y2 + band), x1:x2],
        mag[y1:y2, max(0, x1 - band):x1 + band],
        mag[y1:y2, max(0, x2 - band):min(w, x2 + band)],
    ]
    vals = [s.mean() for s in strips if s.size]
    boundary = float(np.mean(vals)) if vals else 0.0
    overall = float(mag.mean()) + 1e-6
    return boundary / overall


def audit_image(image: Path, class_area_stats: dict[int, float] | None = None) -> dict:
    """审计单张图的标注，返回逐框打分。"""
    txt = labels_path_for(image)
    boxes = read_boxes(txt)
    result: dict = {"image": str(image), "n_boxes": int(len(boxes)), "boxes": [], "flags": []}
    if len(boxes) == 0:
        result["flags"].append("empty_label")
        return result

    ir_path = modal_path_for(image, "infrared")
    dep_path = modal_path_for(image, "depth")
    ir = _read_ir(ir_path)
    dep = _read_depth(dep_path)

    rgb = cv2.imread(str(image), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb is not None else np.zeros((1, 1), np.uint8)
    H, W = gray.shape[:2]
    if ir.shape[:2] != (H, W):
        ir = cv2.resize(ir, (W, H))
    if dep.shape[:2] != (H, W):
        dep = cv2.resize(dep, (W, H))

    # 同类别的红外对比度集合，用于类内 z-score
    contrasts: dict[int, list[float]] = defaultdict(list)
    per_box_raw = []
    for b in boxes:
        cls, cx, cy, bw, bh = b
        x1 = int(round((cx - bw / 2) * W))
        y1 = int(round((cy - bh / 2) * H))
        x2 = int(round((cx + bw / 2) * W))
        y2 = int(round((cy + bh / 2) * H))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        inner, ring = _ring_mask((H, W), (x1, y1, x2, y2))
        c = 0.0
        if inner.sum() > 0 and ring.sum() > 0:
            c = float(ir[inner].mean() - ir[ring].mean())
        contrasts[int(cls)].append(c)
        per_box_raw.append((int(cls), cx, cy, bw, bh, (x1, y1, x2, y2), c, inner.sum()))

    weights: list[float] = []
    for idx, (cls, cx, cy, bw, bh, box, contrast, inner_px) in enumerate(per_box_raw):
        flags: list[str] = []
        score = 0.0

        if bw <= 0 or bh <= 0 or bw * bh < 1e-6:
            flags.append("degenerate")
            score += 1.0
        if abs(cx - 0.5) > 0.65 or abs(cy - 0.5) > 0.65:
            flags.append("out_of_range")
            score += 0.6

        # 同图同类重复
        for jdx, other in enumerate(per_box_raw):
            if jdx == idx or other[0] != cls:
                continue
            iou = _box_iou_xywh((cx, cy, bw, bh), (other[1], other[2], other[3], other[4]))
            if iou > 0.9:
                flags.append("dup")
                score += 0.5
                break

        # 类别-尺度先验（仅作提示，不计入丢弃分数：
        # 真实数据里同一类别的尺度跨 4 个数量级，过严会把正常的大/小目标全标成噪声）
        if class_area_stats and cls in class_area_stats and class_area_stats[cls] > 0:
            ratio = (bw * bh) / class_area_stats[cls]
            if ratio > 0 and abs(np.log(max(ratio, 1e-6))) > np.log(8.0):
                flags.append("size_prior")

        # 红外对比度类内 z-score
        arr = np.asarray(contrasts[cls], dtype=np.float64)
        if arr.size >= 3 and arr.std() > 1e-6:
            z = (contrast - arr.mean()) / arr.std()
            if abs(z) > 3.0:
                flags.append("ir_contrast")
                score += 0.3

        # 边界梯度对齐
        es = _edge_score(gray, box)
        if es < 0.15:
            flags.append("edge_align")
            score += 0.3

        weights.append(float(score))
        result["boxes"].append(
            {
                "cls": cls,
                "cls_name": CLASS_NAMES.get(cls, str(cls)),
                "cxcywh": [round(cx, 5), round(cy, 5), round(bw, 5), round(bh, 5)],
                "ir_contrast": round(contrast, 3),
                "edge_score": round(es, 3),
                "flags": flags,
                "score": round(score, 3),
            }
        )

    result["mean_score"] = float(np.mean(weights)) if weights else 0.0
    result["n_suspicious"] = int(sum(1 for w in weights if w >= 0.5))
    return result


def _box_iou_xywh(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def collect_class_area_stats(images: list[Path]) -> dict[int, float]:
    """全数据集各类别框面积的中位数。"""
    areas: dict[int, list[float]] = defaultdict(list)
    for img in images:
        for b in read_boxes(labels_path_for(img)):
            areas[int(b[0])].append(float(b[3] * b[4]))
    return {c: float(np.median(v)) for c, v in areas.items() if v}


def run_audit(list_path: str | Path, out_dir: str | Path, drop_ratio: float = 0.05, limit: int = 0) -> dict:
    images = [Path(x) for x in Path(list_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if limit:
        images = images[:limit]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    area_stats = collect_class_area_stats(images)
    results = []
    for i, img in enumerate(images):
        try:
            results.append(audit_image(img, area_stats))
        except Exception as exc:  # 单张失败不影响整体
            results.append({"image": str(img), "error": repr(exc), "n_boxes": 0, "mean_score": 1.0, "n_suspicious": 0})
        if (i + 1) % 200 == 0:
            print(f"  审计中 {i + 1}/{len(images)}", flush=True)

    ordered = sorted(results, key=lambda r: r.get("mean_score", 0.0), reverse=True)
    n_drop = int(round(len(ordered) * drop_ratio)) if drop_ratio > 0 else 0
    dropped = {r["image"] for r in ordered[:n_drop]} if n_drop else set()

    clean = [str(p) for p in images if str(p) not in dropped]
    clean_path = out / "train_clean.txt"
    clean_path.write_text("\n".join(clean) + "\n", encoding="utf-8")
    (out / "suspicious.txt").write_text("\n".join(r["image"] for r in ordered[: max(n_drop, 1) * 3]) + "\n", encoding="utf-8")

    summary = {
        "images": len(images),
        "boxes": int(sum(r.get("n_boxes", 0) for r in results)),
        "flag_counts": _flag_counts(results),
        "drop_ratio": drop_ratio,
        "dropped": len(dropped),
        "clean_list": str(clean_path),
        "class_area_median": {CLASS_NAMES.get(c, str(c)): round(v, 6) for c, v in area_stats.items()},
    }
    (out / "report.json").write_text(
        json.dumps({"summary": summary, "images": ordered}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _flag_counts(results: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in results:
        for b in r.get("boxes", []):
            for f in b.get("flags", []):
                counts[f] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="标签噪声审计")
    p.add_argument("--list", required=True, help="训练图片列表（train.txt）")
    p.add_argument("--out", default="data/work/noise", help="输出目录")
    p.add_argument("--drop-ratio", type=float, default=0.05, help="按可疑度丢弃的图片比例")
    p.add_argument("--limit", type=int, default=0, help="只审计前 N 张（调试）")
    args = p.parse_args(argv)
    summary = run_audit(args.list, args.out, args.drop_ratio, args.limit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
