"""COCO 风格目标检测评测（mAP@50-95），仅依赖 numpy。

协议概要
--------
* 数据：12 类（id 0..11），归一化坐标。
  - GT   ``(M, 5)``：``[class_id, cx, cy, w, h]``
  - 预测 ``(N, 6)``：``[class_id, cx, cy, w, h, confidence]``
* 每张图先按置信度取前 ``max_dets``（默认 100）个框，再评测；每图内每个
  类别多出来的框都算 FP。
* 对每个类别、每个 IoU 阈值（0.50, 0.55, ..., 0.95）分别计算 AP。
* 匹配：同一张图内按置信度降序（同分按输入顺序，稳定排序）逐个检测框，
  在同类别的 GT 中找 IoU 最大且尚未匹配、且 IoU >= 阈值的框；找到记 TP，
  否则记 FP。
* AP：101 点插值。recall 阈值 ``r = 0, 0.01, ..., 1.0``；每个 r 取
  ``recall >= r`` 的最大 precision（即 precision 的单调递减包络），
  AP = 101 个 precision 的算术平均。
* 无 GT 的类别：AP 记为 ``-1``，不参与 mAP 的平均，但保留在
  ``per_class_ap50_95`` / ``per_class_ap50`` 中，便于上层诊断。
* 预测框坐标不做 clip（IoU 使用原值）；GT 会先 clip 到 [0, 1]。
* 图像全集以 ``gts`` 的 key 为准；``preds`` 中多出来的 key 被忽略并告警。
  预测缺少某个 key 时按"该图没有预测框"处理。

注意：本实现刻意不做置信度阈值过滤，输入应当是已经按提交规范截断/过滤好的
预测；评测入口会再次执行每图 top-``max_dets`` 截断。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

NUM_CLASSES: int = 12
IOU_THRESHOLDS: tuple[float, ...] = (
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
)

#: 101 点插值使用的 recall 阈值。
_RECALL_THRESHOLDS: np.ndarray = np.linspace(0.0, 1.0, 101, dtype=np.float64)

#: 防止除零的小量，量级与 pycocotools 的 np.spacing(1) 一致。
_EPS: float = float(np.spacing(1))


# ---------------------------------------------------------------------------
# 目录读取
# ---------------------------------------------------------------------------


@dataclass
class PredictionLoadReport:
    """``load_predictions_dir`` 的最近一次统计报告。

    strict=False 时非法行会被跳过并记录在这里；strict=True 时遇到非法行会
    直接抛 ``ValueError``（此时报告只包含抛错前的部分统计）。
    """

    root: str = ""
    files: int = 0
    lines: int = 0
    kept: int = 0
    skipped: int = 0
    truncated: int = 0
    issues: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """生成单行统计摘要。"""
        return (
            f"预测目录 {self.root}: 文件 {self.files} 个, 非空行 {self.lines}, "
            f"合法框 {self.kept}, 跳过非法行 {self.skipped}, "
            f"top-k 截断 {self.truncated} 个框"
        )


_LAST_LOAD_REPORT: PredictionLoadReport | None = None


def get_last_load_report() -> PredictionLoadReport | None:
    """返回最近一次 :func:`load_predictions_dir` 的报告（尚未调用则返回 None）。"""
    return _LAST_LOAD_REPORT


def _iter_nonempty_lines(path: Path):
    """逐行读取文本，产出 ``(行号, 去空白后的行)``，跳过空行。

    使用 ``utf-8-sig`` 兼容 Windows/Excel 可能写入的 BOM。
    """
    with open(path, "r", encoding="utf-8-sig") as fh:
        for lineno, raw in enumerate(fh, 1):
            text = raw.strip()
            if text:
                yield lineno, text


def _parse_prediction_line(text: str) -> list[float]:
    """解析一行预测，返回 6 个 float；非法时抛 ValueError（不含文件名/行号）。"""
    parts = text.split()
    if len(parts) != 6:
        raise ValueError(f"字段数应为 6，实际为 {len(parts)}")
    try:
        vals = [float(part) for part in parts]
    except ValueError as exc:  # 例如 "abc"
        raise ValueError(f"存在无法解析为浮点数的字段（{exc}）") from None
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("含 NaN/Inf")
    cls_f, cx, cy, w, h, conf = vals
    if cls_f != int(cls_f) or not (0 <= int(cls_f) < NUM_CLASSES):
        raise ValueError(f"class_id={cls_f!r} 非法，需为 0..{NUM_CLASSES - 1} 的整数")
    for name, value in (("cx", cx), ("cy", cy), ("w", w), ("h", h), ("confidence", conf)):
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name}={value!r} 越界，应在 [0, 1]")
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"w/h 必须为正，实际 w={w!r}, h={h!r}")
    return vals


def _parse_gt_line(text: str) -> list[float]:
    """解析一行 GT 并 clip 到 [0, 1]；非法时抛 ValueError（不含文件名/行号）。"""
    parts = text.split()
    if len(parts) != 5:
        raise ValueError(f"字段数应为 5，实际为 {len(parts)}")
    try:
        vals = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"存在无法解析为浮点数的字段（{exc}）") from None
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("含 NaN/Inf")
    cls_f, cx, cy, w, h = vals
    if cls_f != int(cls_f) or not (0 <= int(cls_f) < NUM_CLASSES):
        raise ValueError(f"class_id={cls_f!r} 非法，需为 0..{NUM_CLASSES - 1} 的整数")
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"w/h 必须为正，实际 w={w!r}, h={h!r}")

    # GT 允许部分越界，统一 clip 到图像内；完全在图像外的框视为非法标注。
    x1 = min(max(cx - w / 2.0, 0.0), 1.0)
    x2 = min(max(cx + w / 2.0, 0.0), 1.0)
    y1 = min(max(cy - h / 2.0, 0.0), 1.0)
    y2 = min(max(cy + h / 2.0, 0.0), 1.0)
    clipped_w = x2 - x1
    clipped_h = y2 - y1
    if clipped_w <= 0.0 or clipped_h <= 0.0:
        raise ValueError("GT 框完全在 [0, 1] 之外，clip 后面积为 0")
    return [cls_f, (x1 + x2) / 2.0, (y1 + y2) / 2.0, clipped_w, clipped_h]


def load_predictions_dir(
    path: str | Path,
    max_dets: int = 100,
    strict: bool = True,
) -> dict[str, np.ndarray]:
    """读取预测目录下所有 ``*.txt``，返回 ``{stem: (N, 6) float64}``。

    Parameters
    ----------
    path:
        预测目录，每个 txt 一行一个框 ``class_id cx cy w h confidence``。
    max_dets:
        每图最多保留的框数（按 confidence 降序、同分按输入顺序稳定截断）；
        ``None`` 表示不截断。默认 100。
    strict:
        True（默认）遇到非法行立即抛 ``ValueError``，消息包含文件名与行号；
        False 跳过非法行，统计写入 :func:`get_last_load_report` 返回的报告。

    Notes
    -----
    空文件返回 ``(0, 6)``。非法行指：字段数不为 6、class_id 不是 0..11 的
    整数、坐标/置信度不在 [0, 1]、w/h 不为正、含 NaN/Inf。
    """
    global _LAST_LOAD_REPORT

    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"预测目录不存在: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"预测路径不是目录: {root}")
    if max_dets is not None and (not isinstance(max_dets, int) or max_dets < 0):
        raise ValueError(f"max_dets 必须是非负整数或 None，实际为 {max_dets!r}")

    report = PredictionLoadReport(root=str(root))
    _LAST_LOAD_REPORT = report

    files = sorted(root.glob("*.txt"), key=lambda p: p.name)
    result: dict[str, np.ndarray] = {}
    for file_path in files:
        report.files += 1
        rows: list[list[float]] = []
        for lineno, text in _iter_nonempty_lines(file_path):
            report.lines += 1
            try:
                rows.append(_parse_prediction_line(text))
            except ValueError as exc:
                issue = f"{file_path} (line {lineno}): {exc}"
                report.skipped += 1
                report.issues.append(issue)
                if strict:
                    raise ValueError(f"非法预测行: {issue}") from None
        report.kept += len(rows)

        arr = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 6), dtype=np.float64)
        if arr.shape[0] == 0:
            arr = np.zeros((0, 6), dtype=np.float64)
        if max_dets is not None and arr.shape[0] > max_dets:
            order = np.argsort(-arr[:, 5], kind="stable")[:max_dets]
            report.truncated += int(arr.shape[0] - max_dets)
            arr = arr[order]
        result[file_path.stem] = arr

    return result


def load_ground_truth_dir(path: str | Path) -> dict[str, np.ndarray]:
    """读取标注目录下所有 ``*.txt``，返回 ``{stem: (M, 5) float64}``。

    空文件/全空行文件返回 ``(0, 5)``。GT 框会 clip 到 ``[0, 1]``；字段数不对、
    class_id 非法、含 NaN/Inf、w/h 非正或完全在图像外的行会抛 ``ValueError``
    （消息包含文件名与行号）。
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"标注目录不存在: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"标注路径不是目录: {root}")

    result: dict[str, np.ndarray] = {}
    for file_path in sorted(root.glob("*.txt"), key=lambda p: p.name):
        rows: list[list[float]] = []
        for lineno, text in _iter_nonempty_lines(file_path):
            try:
                rows.append(_parse_gt_line(text))
            except ValueError as exc:
                raise ValueError(f"非法标注行: {file_path} (line {lineno}): {exc}") from None
        arr = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 5), dtype=np.float64)
        if arr.shape[0] == 0:
            arr = np.zeros((0, 5), dtype=np.float64)
        result[file_path.stem] = arr
    return result


# ---------------------------------------------------------------------------
# 核心几何 / AP 工具
# ---------------------------------------------------------------------------


def _as_float_boxes(value: Any, cols: int, name: str) -> np.ndarray:
    """把 None / list / ndarray 统一为 ``(N, cols)`` float64 数组。"""
    if value is None:
        return np.zeros((0, cols), dtype=np.float64)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: 无法转换为 float 数组（{exc}）") from None
    if arr.size == 0:
        return np.zeros((0, cols), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != cols:
        raise ValueError(f"{name}: 期望形状 (N, {cols})，实际为 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: 含 NaN/Inf")
    return arr


def _validate_classes(arr: np.ndarray, num_classes: int, name: str) -> np.ndarray:
    """校验 class_id 为 ``[0, num_classes)`` 内的整数，返回 intp 数组。"""
    classes = arr[:, 0]
    rounded = np.rint(classes)
    bad = (rounded != classes) | (rounded < 0) | (rounded >= num_classes)
    if np.any(bad):
        idx = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"{name}: 第 {idx} 个框 class_id={classes[idx]!r} 非法，"
            f"需为 0..{num_classes - 1} 的整数"
        )
    return rounded.astype(np.intp)


def _clip_gt_boxes(boxes: np.ndarray) -> np.ndarray:
    """把 GT 的角点 clip 到 [0, 1] 后重算 ``(cx, cy, w, h)``，不修改输入。"""
    out = boxes.copy()
    if out.shape[0] == 0:
        return out
    x1 = np.clip(boxes[:, 1] - boxes[:, 3] * 0.5, 0.0, 1.0)
    x2 = np.clip(boxes[:, 1] + boxes[:, 3] * 0.5, 0.0, 1.0)
    y1 = np.clip(boxes[:, 2] - boxes[:, 4] * 0.5, 0.0, 1.0)
    y2 = np.clip(boxes[:, 2] + boxes[:, 4] * 0.5, 0.0, 1.0)
    out[:, 1] = (x1 + x2) * 0.5
    out[:, 2] = (y1 + y2) * 0.5
    out[:, 3] = x2 - x1
    out[:, 4] = y2 - y1
    return out


def _box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """计算两组 ``(cx, cy, w, h)`` 框的两两 IoU，返回 ``(Na, Nb)``。

    预测框不 clip：这里直接用输入的原值算角点；GT 由调用方先 clip。
    面积按 ``max(0, x2-x1) * max(0, y2-y1)`` 计算，退化框 IoU 为 0。
    """
    ax1 = boxes_a[:, 0] - boxes_a[:, 2] * 0.5
    ax2 = boxes_a[:, 0] + boxes_a[:, 2] * 0.5
    ay1 = boxes_a[:, 1] - boxes_a[:, 3] * 0.5
    ay2 = boxes_a[:, 1] + boxes_a[:, 3] * 0.5
    bx1 = boxes_b[:, 0] - boxes_b[:, 2] * 0.5
    bx2 = boxes_b[:, 0] + boxes_b[:, 2] * 0.5
    by1 = boxes_b[:, 1] - boxes_b[:, 3] * 0.5
    by2 = boxes_b[:, 1] + boxes_b[:, 3] * 0.5

    inter_w = np.maximum(0.0, np.minimum(ax2[:, None], bx2[None, :]) - np.maximum(ax1[:, None], bx1[None, :]))
    inter_h = np.maximum(0.0, np.minimum(ay2[:, None], by2[None, :]) - np.maximum(ay1[:, None], by1[None, :]))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, _EPS), 0.0)


def _match_image(
    pred: np.ndarray,
    gt: np.ndarray,
    pred_cls: np.ndarray,
    gt_cls: np.ndarray,
    num_classes: int,
    thresholds: np.ndarray,
) -> np.ndarray:
    """对单张图做逐阈值贪心匹配，返回 ``(N, T)`` 的 TP 布尔矩阵。

    对每个阈值独立匹配：按置信度降序（稳定排序）遍历检测框，在同类且未匹配
    的 GT 中取 IoU 最大者，若 IoU >= 阈值则记 TP 并占用该 GT，否则记 FP。
    这里把 10 个阈值放在同一维度上向量化，避免 Python 层逐阈值循环。
    """
    n, m = pred.shape[0], gt.shape[0]
    t = thresholds.shape[0]
    tp = np.zeros((n, t), dtype=bool)
    if n == 0 or m == 0:
        return tp

    iou = _box_iou(pred[:, 1:5], gt[:, 1:5])
    # (C, M) 的同类掩码；不同类的 GT 列在候选里恒为 -1。
    same_class = gt_cls[None, :] == np.arange(num_classes, dtype=np.intp)[:, None]
    other_class = ~same_class

    matched = np.zeros((t, m), dtype=bool)
    rows = np.arange(t)
    order = np.argsort(-pred[:, 5], kind="stable")
    for det_idx in order:
        # (T, M)：已匹配的 GT 和不同类的 GT 都置 -1，argmax 不会选中它们。
        candidates = np.where(matched | other_class[pred_cls[det_idx]][None, :], -1.0, iou[det_idx][None, :])
        best = np.argmax(candidates, axis=1)
        best_iou = candidates[rows, best]
        hit = best_iou >= thresholds
        tp[det_idx] = hit
        if np.any(hit):
            matched[hit, best[hit]] = True
    return tp


def _compute_ap(scores: np.ndarray, tp: np.ndarray, num_pos: int) -> float:
    """按 101 点插值计算单个类别、单个 IoU 阈值的 AP。

    ``scores`` / ``tp`` 是全部图像汇总后的检测（顺序任意；函数内部按分数
    降序、同分保持输入顺序稳定排序）。``num_pos == 0`` 由调用方排除。
    """
    if num_pos <= 0:
        return -1.0
    if scores.size == 0:
        return 0.0

    order = np.argsort(-scores, kind="stable")
    tp_sorted = tp[order].astype(np.float64)
    cum_tp = np.cumsum(tp_sorted)
    cum_fp = np.cumsum(1.0 - tp_sorted)
    recall = cum_tp / float(num_pos)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, _EPS)

    # precision 的单调递减包络：packed[i] = max(precision[i:])。
    envelope = np.maximum.accumulate(precision[::-1])[::-1]

    # recall 单调不减；第一个 recall >= r 的位置对应的包络值就是
    # "recall >= r 的最大 precision"。
    indices = np.searchsorted(recall, _RECALL_THRESHOLDS, side="left")
    sampled = np.zeros(_RECALL_THRESHOLDS.shape[0], dtype=np.float64)
    valid = indices < recall.shape[0]
    sampled[valid] = envelope[indices[valid]]
    return float(sampled.mean())


def _find_threshold(thresholds: tuple[float, ...], target: float) -> int | None:
    """在阈值元组里找目标阈值（容忍浮点误差），找不到返回 None。"""
    for idx, value in enumerate(thresholds):
        if abs(value - target) < 1e-9:
            return idx
    return None


# ---------------------------------------------------------------------------
# 主评测入口
# ---------------------------------------------------------------------------


def evaluate(
    preds: dict[str, np.ndarray],
    gts: dict[str, np.ndarray],
    num_classes: int = NUM_CLASSES,
    iou_thresholds=IOU_THRESHOLDS,
    max_dets: int = 100,
) -> dict:
    """计算 mAP@50-95、mAP50、mAP75、逐类 AP 与数量统计。

    Parameters
    ----------
    preds:
        ``{image_stem: (N, 6) [cls, cx, cy, w, h, conf]}``；值可为 ``None``、
        ``(0, 6)`` 或 ``(0,)``。缺少某个 key 视为该图无预测。
    gts:
        ``{image_stem: (M, 5) [cls, cx, cy, w, h]}``；值可为 ``None`` 或空。
        该 dict 的 key 集合是图像全集。
    num_classes:
        类别数，默认 12。
    iou_thresholds:
        IoU 阈值序列，默认 0.50:0.05:0.95。
    max_dets:
        每图最多评测的预测框数（按置信度取前 k）。默认 100。

    Returns
    -------
    dict
        包含 ``mAP50_95``、``mAP50``、``mAP75``、``per_class_ap50_95``、
        ``per_class_ap50``、``per_class_counts``、``iou_thresholds``、
        ``num_images``、``num_pred_boxes``、``num_gt_boxes``。
        无 GT 的类别其 AP 为 ``-1``；这些类别不参与 mAP 平均。
        若 ``iou_thresholds`` 不含 0.5 / 0.75，对应 mAP 与逐类 AP 为 NaN。

    Notes
    -----
    * AP 是"全数据集统一 PR 曲线"：先把所有图像的同类检测按置信度汇总排序，
      再算 PR，而不是先算每图 AP 再平均。
    * 全部类别都没有 GT 时 mAP 记为 0.0。
    * GT 会 clip 到 [0, 1]；完全在图像外的 GT clip 后退化，会被丢弃并告警。
    * 预测框不 clip。
    """
    if int(num_classes) != num_classes or num_classes <= 0:
        raise ValueError(f"num_classes 必须为正整数，实际为 {num_classes!r}")
    num_classes = int(num_classes)

    thresholds = tuple(float(t) for t in iou_thresholds)
    if not thresholds:
        raise ValueError("iou_thresholds 不能为空")
    if any(not (0.0 <= t <= 1.0) for t in thresholds):
        raise ValueError(f"iou_thresholds 必须在 [0, 1]，实际为 {thresholds!r}")
    if max_dets is not None and (not isinstance(max_dets, int) or max_dets < 0):
        raise ValueError(f"max_dets 必须是非负整数或 None，实际为 {max_dets!r}")

    preds = {} if preds is None else preds
    gts = {} if gts is None else gts

    extra_keys = sorted(set(preds) - set(gts), key=str)
    if extra_keys:
        shown = ", ".join(repr(k) for k in extra_keys[:5])
        more = "" if len(extra_keys) <= 5 else f" 等 {len(extra_keys)} 个"
        warnings.warn(
            f"preds 中有 {len(extra_keys)} 个 key 不在 gts 中，已忽略: {shown}{more}",
            UserWarning,
            stacklevel=2,
        )

    image_keys = sorted(gts, key=str)
    thresholds_arr = np.asarray(thresholds, dtype=np.float64)
    counts = np.zeros(num_classes, dtype=np.int64)
    num_gt_boxes = 0
    num_pred_boxes = 0

    pred_chunks: list[np.ndarray] = []
    tp_chunks: list[np.ndarray] = []

    for key in image_keys:
        name_gt = f"gts[{key!r}]"
        gt = _as_float_boxes(gts[key], 5, name_gt)
        gt_cls = _validate_classes(gt, num_classes, name_gt)
        if gt.shape[0] and (np.any(gt[:, 3] <= 0.0) or np.any(gt[:, 4] <= 0.0)):
            raise ValueError(f"{name_gt}: GT 的 w/h 必须为正")
        gt = _clip_gt_boxes(gt)
        keep = (gt[:, 3] > 0.0) & (gt[:, 4] > 0.0)
        if not np.all(keep):
            dropped = int((~keep).sum())
            warnings.warn(
                f"{name_gt}: {dropped} 个 GT 框完全在 [0, 1] 之外，clip 后退化，已丢弃",
                UserWarning,
                stacklevel=2,
            )
            gt = gt[keep]
            gt_cls = gt_cls[keep]

        name_pred = f"preds[{key!r}]"
        pred = _as_float_boxes(preds.get(key), 6, name_pred)
        pred_cls = _validate_classes(pred, num_classes, name_pred)
        if max_dets is not None and pred.shape[0] > max_dets:
            order = np.argsort(-pred[:, 5], kind="stable")[:max_dets]
            pred = pred[order]
            pred_cls = pred_cls[order]

        counts += np.bincount(gt_cls, minlength=num_classes).astype(np.int64)
        num_gt_boxes += int(gt.shape[0])
        num_pred_boxes += int(pred.shape[0])

        if pred.shape[0]:
            pred_chunks.append(pred)
            tp_chunks.append(_match_image(pred, gt, pred_cls, gt_cls, num_classes, thresholds_arr))

    if pred_chunks:
        all_conf = np.concatenate([p[:, 5] for p in pred_chunks])
        all_cls = np.concatenate([p[:, 0].astype(np.intp) for p in pred_chunks])
        all_tp = np.concatenate(tp_chunks, axis=0)
    else:
        all_conf = np.zeros((0,), dtype=np.float64)
        all_cls = np.zeros((0,), dtype=np.intp)
        all_tp = np.zeros((0, thresholds_arr.shape[0]), dtype=bool)

    num_thresholds = thresholds_arr.shape[0]
    ap_matrix = np.full((num_classes, num_thresholds), -1.0, dtype=np.float64)
    for cls_id in range(num_classes):
        if counts[cls_id] == 0:
            continue
        cls_mask = all_cls == cls_id
        cls_scores = all_conf[cls_mask]
        cls_tp = all_tp[cls_mask]
        for thr_idx in range(num_thresholds):
            ap_matrix[cls_id, thr_idx] = _compute_ap(cls_scores, cls_tp[:, thr_idx], int(counts[cls_id]))

    valid = counts > 0
    per_class_ap50_95 = np.full(num_classes, -1.0, dtype=np.float64)
    per_class_ap50_95[valid] = ap_matrix[valid].mean(axis=1)

    idx50 = _find_threshold(thresholds, 0.5)
    idx75 = _find_threshold(thresholds, 0.75)
    if idx50 is not None:
        per_class_ap50 = np.full(num_classes, -1.0, dtype=np.float64)
        per_class_ap50[valid] = ap_matrix[valid, idx50]
    else:
        # 自定义阈值里没有 0.5 时，AP50 无法定义；保留 NaN 以区别于"无 GT"的 -1。
        per_class_ap50 = np.full(num_classes, np.nan, dtype=np.float64)

    if valid.any():
        map50_95 = float(per_class_ap50_95[valid].mean())
        map50 = float(ap_matrix[valid, idx50].mean()) if idx50 is not None else float("nan")
        map75 = float(ap_matrix[valid, idx75].mean()) if idx75 is not None else float("nan")
    else:
        map50_95 = 0.0
        map50 = 0.0 if idx50 is not None else float("nan")
        map75 = 0.0 if idx75 is not None else float("nan")

    return {
        "mAP50_95": map50_95,
        "mAP50": map50,
        "mAP75": map75,
        "per_class_ap50_95": per_class_ap50_95,
        "per_class_ap50": per_class_ap50,
        "per_class_counts": counts,
        "iou_thresholds": thresholds,
        "num_images": int(len(image_keys)),
        "num_pred_boxes": int(num_pred_boxes),
        "num_gt_boxes": int(num_gt_boxes),
    }


# ---------------------------------------------------------------------------
# 报告 / JSON / CLI
# ---------------------------------------------------------------------------


def _to_builtin(value: Any) -> Any:
    """把 numpy 标量/数组递归转换为 Python 原生类型，便于 json.dump。"""
    if isinstance(value, np.ndarray):
        return [_to_builtin(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def _write_json_report(res: Mapping[str, Any], report_json: str | Path) -> None:
    """把评测结果写成 JSON（所有 float 转为 Python 原生 float）。"""
    target = Path(report_json)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(_to_builtin(dict(res)), fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def evaluate_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    report_json: str | Path | None = None,
) -> dict:
    """便捷入口：读取两个目录 -> 评测 -> 可选写 JSON，返回 :func:`evaluate` 结果。"""
    preds = load_predictions_dir(pred_dir, max_dets=100, strict=True)
    gts = load_ground_truth_dir(gt_dir)
    res = evaluate(preds, gts, max_dets=100)
    if report_json is not None:
        _write_json_report(res, report_json)
    return res


def format_report(res: Mapping[str, Any]) -> str:
    """把评测结果排版成便于打印的表格文本。"""
    iou_thresholds = tuple(res.get("iou_thresholds", ()))
    counts = np.asarray(res.get("per_class_counts", []), dtype=np.int64)
    ap50_95 = np.asarray(res.get("per_class_ap50_95", []), dtype=np.float64)
    ap50 = np.asarray(res.get("per_class_ap50", []), dtype=np.float64)

    def fmt(value: float) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)) or value < 0:
            return "-"
        return f"{value:.4f}"

    lines: list[str] = []
    lines.append("=" * 64)
    lines.append(f"  mAP50-95 : {fmt(float(res.get('mAP50_95', float('nan'))))}")
    lines.append(f"  mAP50    : {fmt(float(res.get('mAP50', float('nan'))))}")
    lines.append(f"  mAP75    : {fmt(float(res.get('mAP75', float('nan'))))}")
    lines.append(
        "  图像数: {images} | GT 框: {gt} | 参与评测的预测框: {pred} | IoU 阈值: {n}".format(
            images=res.get("num_images", 0),
            gt=res.get("num_gt_boxes", 0),
            pred=res.get("num_pred_boxes", 0),
            n=len(iou_thresholds) if iou_thresholds else 0,
        )
    )
    lines.append("-" * 64)
    lines.append(f"{'class':>5}  {'AP50-95':>9}  {'AP50':>9}  {'GT':>6}")
    for cls_id in range(len(counts)):
        lines.append(
            f"{cls_id:>5}  {fmt(float(ap50_95[cls_id])):>9}  "
            f"{fmt(float(ap50[cls_id])):>9}  {int(counts[cls_id]):>6}"
        )
    lines.append("-" * 64)
    lines.append("注: '-' 表示该类无 GT（AP=-1，不计入 mAP）或该指标未定义。")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """``python -m mmd.metrics --pred <dir> --gt <dir>`` 命令行入口。"""
    parser = argparse.ArgumentParser(
        prog="python -m mmd.metrics",
        description="COCO 风格 mAP@50-95 评测（12 类，101 点插值）",
    )
    parser.add_argument("--pred", required=True, help="预测目录（每图一个 txt，6 列）")
    parser.add_argument("--gt", required=True, help="标注目录（每图一个 txt，5 列）")
    parser.add_argument("--json", default=None, help="可选：把结果写到该 JSON 路径")
    parser.add_argument("--max-dets", type=int, default=100, help="每图最多评测的预测框数（默认 100）")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="跳过非法预测行而不是报错（统计会打印到 stderr）",
    )
    args = parser.parse_args(argv)

    try:
        preds = load_predictions_dir(args.pred, max_dets=args.max_dets, strict=not args.no_strict)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    report = get_last_load_report()
    if report is not None and report.skipped:
        print(f"[警告] {report.summary()}", file=sys.stderr)
        for issue in report.issues[:10]:
            print(f"  {issue}", file=sys.stderr)
        if len(report.issues) > 10:
            print(f"  ... 其余 {len(report.issues) - 10} 条省略", file=sys.stderr)

    try:
        gts = load_ground_truth_dir(args.gt)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    res = evaluate(preds, gts, max_dets=args.max_dets)
    print(format_report(res))
    if args.json:
        _write_json_report(res, args.json)
        print(f"\n结果已写入: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
