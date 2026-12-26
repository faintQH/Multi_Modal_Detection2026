"""基于模型-标注一致性（co-teaching 式）的标签清洗。

静态几何审计（``mmd.noise_audit``）只能发现"框歪了/框重复"这类噪声；真正的**漏标**和**错类**
只能通过"模型已经学到的东西 vs 标注"来发现。流程：

1. 用当前权重在**训练集**上做一次低阈值推理（默认 imgsz=640, conf=0.05）；
2. 对每个 GT 框，在同图同类别预测里找 IoU 最大的框：
   - 若 IoU < ``iou-thr``（默认 0.3）→ 该 GT 很可能是错标/漏标背景；
   - 若同类匹配不到、但**其它类别**有高置信且 IoU > 0.6 的框 → 可能是类别标错（class noise）；
3. 统计每图的可疑框比例，输出：
   - ``report.json``：逐图统计与可疑明细；
   - ``train_clean.txt``：丢弃可疑比例 > ``drop-thr`` 的图片；
   - ``train_weighted.txt``：保留全部图片，但把可疑图片重复次数降为 1（去重平衡后可再叠加）。

用法：
    python -m mmd.clean_labels --weights runs/models/e1.pt --list data/work/train.txt \
        --out data/work/clean --imgsz 640 --iou-thr 0.3 --drop-thr 0.5
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

NUM_CLASSES = 12


def labels_path_for(image: Path) -> Path:
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "visible":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"图片路径里没有 'visible' 目录: {image}")


def read_boxes(txt: Path) -> np.ndarray:
    if not txt.is_file():
        return np.zeros((0, 5))
    rows = []
    for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            try:
                rows.append([float(x) for x in parts[:5]])
            except ValueError:
                continue
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def _iou_xywh_mat(gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """(N,4) 与 (M,4) 的 cxcywh IoU 矩阵。"""
    if len(gt) == 0 or len(pr) == 0:
        return np.zeros((len(gt), len(pr)))
    gx1, gy1 = gt[:, 0] - gt[:, 2] / 2, gt[:, 1] - gt[:, 3] / 2
    gx2, gy2 = gt[:, 0] + gt[:, 2] / 2, gt[:, 1] + gt[:, 3] / 2
    px1, py1 = pr[:, 0] - pr[:, 2] / 2, pr[:, 1] - pr[:, 3] / 2
    px2, py2 = pr[:, 0] + pr[:, 2] / 2, pr[:, 1] + pr[:, 3] / 2
    ix = np.clip(np.minimum(gx2[:, None], px2[None]) - np.maximum(gx1[:, None], px1[None]), 0, None)
    iy = np.clip(np.minimum(gy2[:, None], py2[None]) - np.maximum(gy1[:, None], py1[None]), 0, None)
    inter = ix * iy
    ga = np.clip(gt[:, 2], 0, None) * np.clip(gt[:, 3], 0, None)
    pa = np.clip(pr[:, 2], 0, None) * np.clip(pr[:, 3], 0, None)
    union = ga[:, None] + pa[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def predict_train_set(weights: str, images: list[Path], imgsz: int, conf: float, device: str, batch: int) -> dict:
    """在训练图片上推理，返回 {stem: (N,6) 归一化 cxcywh + conf}。"""
    from ultralytics import YOLO

    model = YOLO(weights, task="detect")
    out: dict[str, np.ndarray] = {}
    results = model.predict(
        source=[str(p) for p in images],
        imgsz=imgsz,
        conf=conf,
        iou=0.7,
        max_det=300,
        device=device,
        batch=batch,
        stream=True,
        verbose=False,
        save=False,
    )
    for r in results:
        stem = Path(r.path).stem
        b = r.boxes
        if b is None or len(b) == 0:
            out[stem] = np.zeros((0, 6))
            continue
        xyxy = b.xyxy.cpu().numpy().astype(np.float64)
        confs = b.conf.cpu().numpy().astype(np.float64)
        cls = b.cls.cpu().numpy().astype(np.float64)
        h, w = r.orig_shape
        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2 / w
        cy = (xyxy[:, 1] + xyxy[:, 3]) / 2 / h
        bw = np.clip(xyxy[:, 2] - xyxy[:, 0], 1e-6, None) / w
        bh = np.clip(xyxy[:, 3] - xyxy[:, 1], 1e-6, None) / h
        out[stem] = np.stack([cls, cx, cy, bw, bh, confs], axis=1)
    return out


def analyze(images: list[Path], preds: dict, iou_thr: float, cls_iou_thr: float = 0.6) -> dict:
    """逐图比较 GT 与预测。"""
    per_image = []
    flags = Counter()
    for img in images:
        gt = read_boxes(labels_path_for(img))
        pr = preds.get(img.stem, np.zeros((0, 6)))
        n = len(gt)
        if n == 0:
            per_image.append({"image": str(img), "gt": 0, "missed": 0, "class_conflict": 0, "suspect_ratio": 0.0})
            continue
        missed = 0
        conflicts = 0
        suspects = 0
        details = []
        for row in gt:
            c = int(row[0])
            same = pr[pr[:, 0].astype(int) == c] if len(pr) else np.zeros((0, 6))
            iou = _iou_xywh_mat(row[None, 1:5], same[:, 1:5]) if len(same) else np.zeros((1, 0))
            best = float(iou.max()) if iou.size else 0.0
            reason = None
            if best < iou_thr:
                suspects += 1
                reason = "missed"
                missed += 1
                if len(pr):
                    other = pr[pr[:, 0].astype(int) != c]
                    if len(other):
                        iou_o = _iou_xywh_mat(row[None, 1:5], other[:, 1:5])
                        j = int(np.argmax(iou_o[0]))
                        if iou_o[0, j] >= cls_iou_thr:
                            # 同一处被模型判成另一类：更可能是类别标错，单独计数
                            missed -= 1
                            conflicts += 1
                            reason = f"class_conflict(pred={int(other[j, 0])},conf={other[j, 5]:.2f})"
            flags[reason or "ok"] += 1
            details.append({"cls": c, "best_iou": round(best, 3), "flag": reason})
        per_image.append(
            {
                "image": str(img),
                "gt": n,
                "missed": missed,
                "class_conflict": conflicts,
                "suspect_ratio": round(suspects / max(n, 1), 4),
                "boxes": details,
            }
        )
    return {"images": per_image, "flags": dict(flags)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="基于模型-标注一致性的标签清洗")
    p.add_argument("--weights", required=True)
    p.add_argument("--list", required=True, help="训练图片列表")
    p.add_argument("--out", default="data/work/clean")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--iou-thr", type=float, default=0.3)
    p.add_argument("--drop-thr", type=float, default=0.5, help="可疑框比例超过该值则丢弃整图")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))

    images = [Path(x) for x in Path(args.list).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit:
        images = images[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[clean] 在 {len(images)} 张训练图上推理 ...", flush=True)
    preds = predict_train_set(args.weights, images, args.imgsz, args.conf, args.device, args.batch)
    res = analyze(images, preds, args.iou_thr)

    dropped = [r["image"] for r in res["images"] if r["suspect_ratio"] > args.drop_thr]
    drop_set = set(dropped)
    clean = [str(p) for p in images if str(p) not in drop_set]
    (out / "train_clean.txt").write_text("\n".join(clean) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "images": len(images),
        "dropped": len(dropped),
        "kept": len(clean),
        "flags": res["flags"],
        "mean_suspect_ratio": round(float(np.mean([r["suspect_ratio"] for r in res["images"]])), 4),
        "drop_thr": args.drop_thr,
        "clean_list": str(out / "train_clean.txt"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
