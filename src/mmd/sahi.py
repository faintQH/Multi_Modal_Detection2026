"""SAHI 式原图切片推理：把高分辨率原图切成局部瓦片分别检测，再映射回原图坐标。

动机：数据集原图是 1920×1080，而常规推理会把整图缩到 imgsz（如 960），小目标丢像素。
切片让每个瓦片以**原始分辨率**进模型（960 瓦片 → imgsz 960，不缩放），
中位目标（约 35px）因此从 17px 恢复到 35px。

设计要点：
* 三模态图像用 ultralytics 的 ``read_three_modal_image`` 读成 HxWx7，切片时三模态天然同步；
* 瓦片以 ``list[np.ndarray]`` 一次性传给 ``model.predict``（ultralytics 走 LoadPilAndNumpy，支持 7 通道）；
* 全图视图可选（``global_scales``），用于兜住被瓦片边缘切断的大目标；
  注意：对 640×360 的小图，ultralytics 的 letterbox 会把内容放大 1.5× 到 960×540，
  这与原生尺度瓦片训练里小图的处理一致，属于分布内；
* 输出与常规推理一致：(N,4) xyxy（原图像素）、conf、cls、原图 (h,w)，交给上层统一做 WBF。
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

__all__ = ["tile_origins", "predict_sliced"]


def tile_origins(h: int, w: int, size: int, overlap: float) -> list[tuple[int, int]]:
    """计算瓦片左上角坐标。小于 size 的边只生成一个起始点（0）。"""
    if not (0 <= overlap < 1):
        raise ValueError(f"overlap 必须在 [0,1)，实际 {overlap}")
    size = int(size)

    def starts(total: int) -> list[int]:
        if total <= size:
            return [0]
        step = max(1, int(round(size * (1 - overlap))))
        n = max(2, math.ceil((total - size) / step) + 1)
        # 均匀分布 n 个起点，让重叠尽量平均，避免末端挤出大量重复瓦片
        if n == 2:
            return [0, total - size]
        return sorted({int(round(i * (total - size) / (n - 1))) for i in range(n)})

    return [(x, y) for y in starts(h) for x in starts(w)]


def _read_7ch(path: Path) -> np.ndarray:
    from ultralytics.data.multimodal import read_three_modal_image

    return read_three_modal_image(str(path))


def _append_boxes(store, r, dx: float = 0.0, dy: float = 0.0, clip: tuple[int, int] | None = None):
    """把一次 predict 的框（可选平移/裁剪）塞进 store。"""
    if r.boxes is None or len(r.boxes) == 0:
        return
    b = r.boxes.xyxy.cpu().numpy().astype(np.float64)
    if dx or dy:
        b[:, [0, 2]] += dx
        b[:, [1, 3]] += dy
    if clip is not None:
        w, h = clip
        np.clip(b[:, [0, 2]], 0, w, out=b[:, [0, 2]])
        np.clip(b[:, [1, 3]], 0, h, out=b[:, [1, 3]])
    store.append((b, r.boxes.conf.cpu().numpy().astype(np.float64),
                  r.boxes.cls.cpu().numpy().astype(np.float64)))


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, 0] * wh[:, 1]
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def class_wise_nms(
    boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_thr: float, max_det: int = 300
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按类别做贪心 NMS；用于把"同一模型多瓦片"的重复框先合并掉。"""
    if len(boxes) == 0 or iou_thr <= 0:
        return boxes, scores, labels
    keep_all: list[int] = []
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        b = boxes[idx]
        remaining = np.arange(len(idx))
        while remaining.size:
            i = remaining[0]
            keep_all.append(int(idx[i]))
            if remaining.size == 1:
                break
            ious = _iou_one_to_many(b[i], b[remaining[1:]])
            remaining = remaining[1:][ious < iou_thr]
    if not keep_all:
        return boxes[:0], scores[:0], labels[:0]
    keep = np.asarray(keep_all, dtype=np.int64)
    order = np.argsort(-scores[keep], kind="stable")
    keep = keep[order][:max_det]
    return boxes[keep], scores[keep], labels[keep]


def predict_sliced(
    model,
    image_paths: list[Path],
    tile_imgsz: int,
    slice_size: int,
    overlap: float = 0.2,
    global_scales: tuple[int, ...] | list[int] = (),
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 300,
    device: str = "0",
    batch: int = 8,
    progress_every: int = 50,
    post_nms: float = 0.5,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]]:
    """对每张图做「可选的整图视图 + 多个原生分辨率瓦片」推理。

    ``tile_imgsz`` 是瓦片送进网络时的 imgsz，应等于 ``slice_size``（1:1 原生分辨率）；
    ``global_scales`` 是整图视图的 imgsz 列表（每个尺度一次前向）。
    ``post_nms`` 在拼接所有视图后按类做一次 NMS（>0 时启用），先把同一模型不同瓦片/
    尺度产生的重复框合并，再交给上层做跨模型 WBF。
    返回结构与 ``mmd.predict.collect_predictions`` 相同。
    """
    if int(tile_imgsz) != int(slice_size):
        raise ValueError(f"切片模式下 tile_imgsz 必须等于 slice_size，实际 {tile_imgsz} vs {slice_size}")

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]] = {}
    t0 = time.time()

    for i, path in enumerate(image_paths, 1):
        arr = _read_7ch(path)
        h, w = arr.shape[:2]
        store: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        # 1) 整图视图（可选，可多尺度）
        for gs in global_scales:
            r = model.predict(source=np.ascontiguousarray(arr), imgsz=int(gs), conf=conf, iou=iou,
                              max_det=max_det, device=device, verbose=False, save=False)[0]
            _append_boxes(store, r)

        # 2) 原生分辨率瓦片（图足够大时）
        if slice_size < min(h, w):
            origins = tile_origins(h, w, slice_size, overlap)
            crops = [np.ascontiguousarray(arr[y : y + slice_size, x : x + slice_size]) for x, y in origins]
            results = model.predict(source=crops, imgsz=tile_imgsz, conf=conf, iou=iou,
                                    max_det=max_det, device=device, verbose=False, save=False, batch=batch)
            for (x0, y0), r in zip(origins, results):
                _append_boxes(store, r, dx=x0, dy=y0, clip=(w, h))

        if not store:
            out[path.stem] = (np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), (h, w))
        else:
            boxes = np.concatenate([s[0] for s in store], 0)
            confs = np.concatenate([s[1] for s in store], 0)
            clss = np.concatenate([s[2] for s in store], 0)
            if post_nms and post_nms > 0:
                boxes, confs, clss = class_wise_nms(boxes, confs, clss, post_nms, max_det=max_det)
            out[path.stem] = (boxes, confs, clss, (h, w))

        if progress_every and i % progress_every == 0:
            print(f"[sahi] {i}/{len(image_paths)} 张，{time.time() - t0:.1f}s", flush=True)

    return out
