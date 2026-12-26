"""推理入口：多模型 / 多尺度 TTA + 加权框融合（WBF），输出竞赛提交格式。

流程：
1. 对每个权重、每个推理尺寸跑一次 ``YOLO.predict``（极低 conf，保留候选；``--augment``
   再叠加 ultralytics 内置的多尺度 + 翻转 TTA）；
2. 把所有候选框统一到归一化 cxcywh，按图、按类别做 WBF 融合；
3. 逐图写出 ``<stem>.txt``（无目标写空文件），并打包 ``results.zip``。

示例：
    python -m mmd.predict --weights runs/models/e1.pt --extra runs/models/e2.pt \
        --source data/raw/Test1000/visible --scales 640,800 --augment --zip
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# 与训练一致：推理侧也关掉 OpenCV 的 OpenCL/T-API（避免 cv2.UMat 与 ptxas 编译问题）。
try:
    import cv2

    cv2.ocl.setUseOpenCL(False)
except Exception:  # noqa: BLE001
    pass


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="三模态检测推理 + TTA + WBF + 提交打包")
    p.add_argument("--weights", required=True, help="主权重 best.pt")
    p.add_argument("--extra", nargs="*", default=[], help="额外权重（集成）")
    p.add_argument("--source", required=True, help="测试图片目录（visible）")
    p.add_argument("--out", default="runs/pred/exp", help="输出目录")
    p.add_argument("--scales", default="640", help="逗号分隔的推理尺寸，如 640,800")
    p.add_argument("--augment", action="store_true", help="启用 ultralytics 内置多尺度+翻转 TTA")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7, help="单模型 NMS IoU")
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--wbf-iou", type=float, default=0.6)
    p.add_argument("--wbf-strategy", default="avg", choices=["avg", "max"])
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    p.add_argument("--slice", type=int, default=0,
                   help="SAHI 切片边长（像素）；>0 时启用原生分辨率切片推理，例如 960")
    p.add_argument("--slice-overlap", type=float, default=0.2, help="切片重叠率")
    p.add_argument("--slice-nms", type=float, default=0.5,
                   help="切片模式下同一模型的多视图先去重用的按类 NMS IoU（<=0 关闭）")
    p.add_argument("--no-global", action="store_true", help="切片模式下不再做全图视图")
    p.add_argument("--wbf-num-models", type=int, default=0,
                   help="WBF 的共识惩罚分母；0 表示用视图数。设 1 关闭共识惩罚（异构/SAHI 集成推荐试）")
    p.add_argument("--zip", action="store_true", help="生成 results.zip")
    p.add_argument("--eval-gt", default="", help="若给出标注目录，则跑完顺带评测 mAP@50-95")
    return p


# ----------------------------------------------------------------------------------
# WBF
# ----------------------------------------------------------------------------------
def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xyxy 形式的 IoU 矩阵，形状 (len(a), len(b))。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def weighted_box_fusion(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    num_models: int,
    iou_thr: float = 0.6,
    strategy: str = "avg",
    max_cluster_iou_check: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """标准 WBF（Solovyev et al., 2021），xyxy 坐标，按类别独立聚类。

    与 NMS 不同，WBF 对同类、互相重叠的框做加权平均，可以在集成/多尺度场景下更充分地利用
    各视图的定位信息（对 mAP50-95 尤其重要，因为它对定位精度敏感）。

    Args:
        boxes: (N,4) 所有候选框（全部模型/尺度展开后的）。
        scores: (N,) 置信度。
        labels: (N,) 类别。
        num_models: 参与融合的"视图"数量，用于惩罚只被少数视图检出的框。
        iou_thr: 聚类 IoU 阈值。
        strategy: 簇内分数合并方式，"avg" 或 "max"。

    Returns:
        (fused_boxes, fused_scores, fused_labels)
    """
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))

    order = np.argsort(-scores, kind="stable")
    boxes, scores, labels = boxes[order], scores[order], labels[order]

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_labels: list[float] = []

    for lab in np.unique(labels):
        mask = labels == lab
        b_cls = boxes[mask]
        s_cls = scores[mask]
        clusters: list[dict] = []
        rep_boxes = np.zeros((0, 4), dtype=np.float64)
        for i in range(len(b_cls)):
            b = b_cls[i]
            if len(clusters):
                ious = _iou_matrix(b[None, :], rep_boxes)[0]
                j = int(np.argmax(ious))
                best = float(ious[j])
            else:
                j, best = -1, 0.0
            if best >= iou_thr and j >= 0:
                c = clusters[j]
                c["boxes"].append(b)
                c["scores"].append(float(s_cls[i]))
                # 用簇内加权均值更新代表框，后续框与"当前融合结果"比较更稳
                cb = np.asarray(c["boxes"])
                cs = np.asarray(c["scores"])
                rep_boxes[j] = (cb * cs[:, None]).sum(0) / max(cs.sum(), 1e-9)
            else:
                clusters.append({"boxes": [b], "scores": [float(s_cls[i])]})
                rep_boxes = np.vstack([rep_boxes, b[None, :]])

        for c in clusters:
            cb = np.asarray(c["boxes"], dtype=np.float64)
            cs = np.asarray(c["scores"], dtype=np.float64)
            w = cs if strategy == "max" else cs * (cs > 0)
            w_sum = w.sum()
            fused = cb.mean(0) if w_sum <= 0 else (cb * w[:, None]).sum(0) / w_sum
            score = float(cs.mean()) * min(1.0, len(cs) / max(1, num_models))
            out_boxes.append(fused)
            out_scores.append(score)
            out_labels.append(float(lab))

    return np.asarray(out_boxes), np.asarray(out_scores), np.asarray(out_labels)


def xyxy_to_cxcywh_norm(boxes: np.ndarray, w: float, h: float) -> np.ndarray:
    """像素 xyxy → 归一化 cxcywh。"""
    out = boxes.astype(np.float64).copy()
    if len(out) == 0:
        return np.zeros((0, 4))
    out[:, [0, 2]] /= max(w, 1e-9)
    out[:, [1, 3]] /= max(h, 1e-9)
    out[:, 0:2] = np.clip(out[:, 0:2], 0.0, 1.0)
    out[:, 2:4] = np.clip(out[:, 2:4], 0.0, 1.0)
    cx = (out[:, 0] + out[:, 2]) / 2
    cy = (out[:, 1] + out[:, 3]) / 2
    bw = np.clip(out[:, 2] - out[:, 0], 1e-6, 1.0)
    bh = np.clip(out[:, 3] - out[:, 1], 1e-6, 1.0)
    return np.stack([cx, cy, bw, bh], axis=1)


# ----------------------------------------------------------------------------------
# 推理
# ----------------------------------------------------------------------------------
def collect_predictions(model, source: str, imgsz: int, args) -> dict[str, tuple]:
    """跑一个已加载的模型 + 一个尺寸，返回每张图的 (xyxy, conf, cls, (h,w))。"""
    results = model.predict(
        source=source,
        imgsz=imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        augment=args.augment,
        device=args.device,
        batch=args.batch,
        stream=True,
        verbose=False,
        save=False,
        half=False,
    )
    out: dict[str, tuple] = {}
    for i, r in enumerate(results):
        if args.limit and i >= args.limit:
            break
        stem = Path(r.path).stem
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            out[stem] = (np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), r.orig_shape)
            continue
        out[stem] = (
            boxes.xyxy.cpu().numpy().astype(np.float64),
            boxes.conf.cpu().numpy().astype(np.float64),
            boxes.cls.cpu().numpy().astype(np.float64),
            r.orig_shape,
        )
    return out


def fuse_views(
    views: list[dict], wbf_iou: float, strategy: str, num_models_override: int = 0
) -> dict[str, np.ndarray]:
    """把多个视图的预测按图做 WBF，输出归一化 (N,6) [cls,cx,cy,w,h,conf]。"""
    stems: list[str] = []
    seen: set[str] = set()
    for v in views:
        for k in v:
            if k not in seen:
                seen.add(k)
                stems.append(k)

    fused: dict[str, np.ndarray] = {}
    for stem in stems:
        boxes_all, scores_all, labels_all = [], [], []
        shape = None
        n_views = 0
        for v in views:
            if stem not in v:
                continue
            xyxy, conf, cls, shp = v[stem]
            shape = shp if shape is None else shape
            n_views += 1
            if len(xyxy):
                boxes_all.append(xyxy)
                scores_all.append(conf)
                labels_all.append(cls)
        if not boxes_all:
            fused[stem] = np.zeros((0, 6))
            continue
        b = np.concatenate(boxes_all, 0)
        s = np.concatenate(scores_all, 0)
        l = np.concatenate(labels_all, 0)
        n_models = num_models_override if num_models_override > 0 else n_views
        fb, fs, fl = weighted_box_fusion(b, s, l, num_models=n_models, iou_thr=wbf_iou, strategy=strategy)
        h, w = shape
        fused[stem] = np.concatenate([fl[:, None], xyxy_to_cxcywh_norm(fb, w, h), fs[:, None]], axis=1)
    return fused


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    from mmd.submission import pack_results, write_results

    source = Path(args.source) if Path(args.source).is_absolute() else (ROOT / args.source)
    img_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    if source.is_file() and source.suffix.lower() == ".txt":
        # 支持传入图片列表（prepare 生成的 val.txt 等）
        listed = [Path(x.strip()) for x in source.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not listed:
            print(f"[predict] 列表为空: {source}")
            return 2
        stems = [p.stem for p in listed]
        image_paths = listed
        src_arg = str(source)
    elif source.is_dir():
        img_files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in img_ext)
        if not img_files:
            print(f"[predict] 源目录没有图片: {source}")
            return 2
        stems = [p.stem for p in img_files]
        image_paths = img_files
        src_arg = str(source)
    else:
        print(f"[predict] 找不到测试目录/列表: {source}")
        return 2

    weights = [args.weights, *args.extra]
    weights = [w if Path(w).is_absolute() else str(ROOT / w) for w in weights]
    for w in weights:
        if not Path(w).is_file():
            print(f"[predict] 找不到权重: {w}")
            return 2

    scales = [int(x) for x in str(args.scales).split(",") if x.strip()]
    views = []
    t0 = time.time()
    from ultralytics import YOLO

    if args.slice > 0:
        from mmd.sahi import predict_sliced

        use_paths = image_paths[: args.limit] if args.limit else image_paths
        global_scales: tuple[int, ...] = () if args.no_global else tuple(scales)
        print(f"[predict] SAHI 模式：瓦片 {args.slice}px（1:1 原生）/ 重叠 {args.slice_overlap} / "
              f"整图视图 {global_scales if global_scales else '无'}", flush=True)

    for w in weights:
        model = YOLO(str(w), task="detect")
        if args.slice > 0:
            print(f"[predict] {Path(w).name} SAHI 瓦片 {args.slice} ...", flush=True)
            views.append(
                predict_sliced(
                    model, use_paths, args.slice, args.slice, args.slice_overlap,
                    global_scales=global_scales, conf=args.conf, iou=args.iou,
                    max_det=args.max_det, device=args.device, batch=args.batch,
                    post_nms=args.slice_nms,
                )
            )
            continue
        for sz in scales:
            print(f"[predict] {Path(w).name} @ imgsz={sz} ...", flush=True)
            views.append(collect_predictions(model, src_arg, sz, args))
    print(f"[predict] {len(views)} 个视图，推理耗时 {time.time() - t0:.1f}s", flush=True)

    fused = fuse_views(views, args.wbf_iou, args.wbf_strategy, num_models_override=args.wbf_num_models)
    print(f"[predict] 融合完成，共 {len(fused)} 张图", flush=True)

    out_dir = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    txt_dir = out_dir / "labels"
    missing = [s for s in stems if s not in fused]
    for s in missing:
        fused[s] = np.zeros((0, 6))
    if missing:
        print(f"[predict] {len(missing)} 张图没有任何检测结果，将写空文件")
    report = write_results(fused, stems, txt_dir)
    print(f"[predict] 写出 {report['written']} 个 txt（空文件 {report['empty']}）→ {txt_dir}")

    if args.zip:
        zip_path = out_dir / "results.zip"
        pack_results(txt_dir, zip_path, expected_stems=stems)
        print(f"[predict] 已打包: {zip_path}")

    if args.eval_gt:
        from mmd.metrics import evaluate_dirs, format_report

        res = evaluate_dirs(str(txt_dir), str(ROOT / args.eval_gt), report_json=str(out_dir / "metrics.json"))
        print(format_report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
