"""官方三模态数据集的自动发现、完整性审计、标签统计与训练/验证划分。

典型用法（在本项目根目录执行，先把 src 加入 PYTHONPATH）::

    set PYTHONPATH=D:\\workwork\\mmd2026\\src
    D:\\workwork\\mmd2026\\.venv\\Scripts\\python.exe -m mmd.prepare --raw data\\raw --out data\\work

也可以直接进入 src 目录执行 ``python -m mmd.prepare``。脚本只依赖
numpy / opencv-python，所有路径均使用 pathlib 处理，兼容 Windows 反斜杠路径。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 常量：12 个类别与目录别名
# ---------------------------------------------------------------------------

CLASS_NAMES: tuple[str, ...] = (
    "person",
    "boat",
    "animal",
    "seat",
    "sign",
    "bicycle",
    "car",
    "ball",
    "light",
    "garbage can",
    "uav",
    "tricycle",
)
NUM_CLASSES: int = len(CLASS_NAMES)

# 三个模态的目录名别名（全部小写匹配）
MODALITY_ALIASES: dict[str, tuple[str, ...]] = {
    "visible": ("visible", "rgb", "img", "image", "images", "color", "vis"),
    "infrared": ("infrared", "ir", "thermal", "infra", "infrareds"),
    "depth": ("depth", "depthmap", "depths", "dep"),
}
LABEL_DIR_ALIASES: tuple[str, ...] = ("labels", "label", "annotations", "anno", "txt")
IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm"}
)
# 越界判断的浮点容差
EPS: float = 1e-9
# 报告中每个列表最多保留多少条样例，避免大目录把 json 撑爆
SAMPLE_CAP: int = 20


# ---------------------------------------------------------------------------
# 基础工具：Windows 下安全读写非 ASCII 路径
# ---------------------------------------------------------------------------


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    """用 ``np.fromfile + cv2.imdecode`` 读取图片，避免 Windows 中文路径失败。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def _posix(path: Path) -> str:
    """绝对路径统一转成正斜杠字符串（方便 ultralytics 与 yaml 解析）。"""
    return path.resolve().as_posix()


def _capped(items: Sequence[Any], cap: int = SAMPLE_CAP) -> list[Any]:
    """只保留前 cap 条样例。"""
    return list(items[:cap])


# ---------------------------------------------------------------------------
# 目录自动发现
# ---------------------------------------------------------------------------


@dataclass
class ModalityLayout:
    """某一划分（train / test）下三个模态目录的定位结果。"""

    split: str
    root: Path  # 同时包含三个模态子目录的那一层
    modalities: dict[str, Path]
    labels: Path | None = None
    level: int = 0  # 相对 raw 根的深度，越浅越优先

    @property
    def visible(self) -> Path:
        return self.modalities["visible"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": _posix(self.root),
            "modalities": {k: _posix(v) for k, v in sorted(self.modalities.items())},
            "labels": _posix(self.labels) if self.labels else None,
            "level": self.level,
            "n_visible_images": _count_images(self.visible),
        }


@dataclass
class DiscoveryResult:
    """自动发现的总结果。"""

    raw_root: Path
    layouts: dict[str, ModalityLayout] = field(default_factory=dict)
    dataset_root: Path | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "raw_root": _posix(self.raw_root),
            "dataset_root": _posix(self.dataset_root) if self.dataset_root else None,
            "splits": {k: v.as_dict() for k, v in sorted(self.layouts.items())},
            "candidates": self.candidates,
            "warnings": list(self.warnings),
        }


def _iter_dirs(root: Path, max_depth: int = 5) -> Iterable[tuple[Path, int]]:
    """广度可控地遍历目录（不进入隐藏目录 / 缓存目录）。"""
    root = root.resolve()
    for current, dirs, _files in os.walk(root):
        current_path = Path(current)
        try:
            depth = len(current_path.relative_to(root).parts)
        except ValueError:  # pragma: no cover - 理论上不会发生
            depth = 0
        dirs[:] = [
            d
            for d in sorted(dirs, key=str.lower)
            if not d.startswith(".")
            and d.lower() not in {"__pycache__", "$recycle.bin", "system volume information"}
        ]
        if depth >= max_depth:
            dirs[:] = []
        yield current_path, depth


def _match_modalities(folder: Path) -> dict[str, Path] | None:
    """若 folder 下同时存在三类模态子目录，返回 {模态: 路径}；否则返回 None。"""
    try:
        entries = list(folder.iterdir())
    except (OSError, PermissionError):
        return None
    children: dict[str, Path] = {}
    for child in sorted(entries, key=lambda p: p.name.lower()):
        if child.is_dir() and child.name.lower() not in children:
            children[child.name.lower()] = child
    found: dict[str, Path] = {}
    for modality, aliases in MODALITY_ALIASES.items():
        for alias in aliases:
            if alias in children:
                found[modality] = children[alias]
                break
    return found if len(found) == 3 else None


def _find_labels(root: Path, raw_root: Path) -> Path | None:
    """在划分根目录或其父目录（但不越过 raw 根）寻找 labels 目录。"""
    raw_resolved = raw_root.resolve()
    for base in (root, root.parent):
        try:
            base.relative_to(raw_resolved)
        except ValueError:
            continue
        if not base.is_dir():
            continue
        try:
            entries = list(base.iterdir())
        except (OSError, PermissionError):
            continue
        for alias in LABEL_DIR_ALIASES:
            for child in entries:
                if child.is_dir() and child.name.lower() == alias:
                    return child
    return None


def _classify_split(path: Path, raw_root: Path) -> str | None:
    """根据路径名判断属于 train 还是 test。"""
    try:
        rel_parts = list(path.relative_to(raw_root.resolve()).parts)
    except ValueError:
        rel_parts = []
    names = [path.name, *rel_parts]
    # 从最靠近模态目录的一层往外找，优先使用更深层的标记
    for name in names:
        low = name.lower()
        if "test" in low:
            return "test"
        if "train" in low:
            return "train"
    return None


def _count_images(folder: Path) -> int:
    try:
        return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    except (OSError, PermissionError):
        return 0


def discover_modality_dirs(raw_root: str | Path, max_depth: int = 5) -> DiscoveryResult:
    """在 raw_root 下递归寻找同时含三类模态子目录的那一层。

    兼容：
    * ``Train2000/`` 与 ``train2000/`` 大小写；
    * ``Train2000/Train2000/visible`` 之类的一层嵌套；
    * ``visible`` 被命名成 ``rgb`` / ``img`` / ``image``；
    * raw_root 本身就是一个划分目录（flat 布局）。
    """
    raw = Path(raw_root)
    result = DiscoveryResult(raw_root=raw)
    if not raw.is_dir():
        result.warnings.append(f"原始数据根目录不存在：{raw}")
        return result

    raw_resolved = raw.resolve()
    discovered: dict[str, list[ModalityLayout]] = {}
    for folder, depth in _iter_dirs(raw, max_depth=max_depth):
        modalities = _match_modalities(folder)
        if modalities is None:
            continue
        labels = _find_labels(folder, raw_resolved)
        split = _classify_split(folder, raw_resolved)
        if split is None:
            # 没有任何 train/test 名称标记时：有 labels 视为 train，否则视为 test
            split = "train" if labels is not None else "test"
            result.warnings.append(
                f"目录 {folder} 未包含 train/test 标记，按 {split} 处理。"
            )
        layout = ModalityLayout(
            split=split,
            root=folder,
            modalities=modalities,
            labels=labels,
            level=depth,
        )
        discovered.setdefault(split, []).append(layout)
        result.candidates.append(
            {
                "split": split,
                "root": _posix(folder),
                "level": depth,
                "modalities": {k: _posix(v) for k, v in sorted(modalities.items())},
                "n_visible_images": _count_images(modalities["visible"]),
            }
        )

    for split, layouts in sorted(discovered.items()):
        # 优先图片更多的一层；数量相同则取更浅的一层
        layouts.sort(key=lambda x: (_count_images(x.visible), -x.level), reverse=True)
        result.layouts[split] = layouts[0]
        if len(layouts) > 1:
            others = ", ".join(_posix(x.root) for x in layouts[1:])
            result.warnings.append(
                f"{split} 存在多个候选布局，已采用 {_posix(layouts[0].root)}；忽略：{others}"
            )

    if len(result.layouts) >= 2:
        parents = [str(layout.root.parent) for layout in result.layouts.values()]
        try:
            result.dataset_root = Path(os.path.commonpath(parents))
        except ValueError:
            result.dataset_root = raw_resolved
    elif result.layouts:
        only = next(iter(result.layouts.values()))
        # 若 raw 本身就是划分目录（flat 布局），path 仍取 raw；否则取划分目录的父级
        result.dataset_root = raw_resolved if only.root.resolve() == raw_resolved else only.root.parent

    # 目录名别名提示：baseline 的多模态加载器是按字面量 visible/infrared/depth 拼接的
    for split, layout in result.layouts.items():
        alias = {
            modality: folder.name
            for modality, folder in layout.modalities.items()
            if folder.name.lower() != modality
        }
        if alias:
            result.warnings.append(
                f"{split} 使用了非标准模态目录名 {alias}；prepare 本身兼容，但 baseline 的 "
                "7 通道加载器要求目录名为 visible/infrared/depth，训练前可能需要重命名或建立目录联接。"
            )
        if layout.labels is not None and layout.labels.name.lower() != "labels":
            result.warnings.append(
                f"{split} 标签目录名为 {layout.labels.name}；baseline 的 img2label_paths 按字面量 "
                "labels 拼路径，训练前可能需要重命名或建立目录联接。"
            )
    return result


# ---------------------------------------------------------------------------
# 文件配对与完整性审计
# ---------------------------------------------------------------------------


@dataclass
class SplitFiles:
    """一个划分下三个模态的文件索引（stem -> 路径）。"""

    split: str
    layout: ModalityLayout
    files: dict[str, dict[str, Path]]
    duplicates: dict[str, list[str]]

    @property
    def stems(self) -> list[str]:
        return sorted(self.files, key=str.lower)

    @property
    def paired_stems(self) -> list[str]:
        return [s for s in self.stems if len(self.files[s]) == 3]

    def visible_path(self, stem: str) -> Path:
        return self.files[stem]["visible"]


def _collect_split_files(layout: ModalityLayout) -> SplitFiles:
    files: dict[str, dict[str, Path]] = {}
    duplicates: dict[str, list[str]] = {}
    for modality, folder in layout.modalities.items():
        bucket: dict[str, Path] = {}
        try:
            entries = sorted(folder.iterdir(), key=lambda p: (p.name.lower(), p.name))
        except (OSError, PermissionError):
            entries = []
        for path in entries:
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            stem = path.stem
            if stem in bucket:
                key = f"{modality}:{stem}"
                duplicates.setdefault(key, [bucket[stem].name]).append(path.name)
                continue
            bucket[stem] = path
        for stem, path in bucket.items():
            files.setdefault(stem, {})[modality] = path
    return SplitFiles(split=layout.split, layout=layout, files=files, duplicates=duplicates)


@dataclass
class BoxRecord:
    """一条合法的 YOLO 标注框。"""

    stem: str
    cls: int
    cx: float
    cy: float
    w: float
    h: float
    line_no: int

    @property
    def area(self) -> float:
        """归一化面积 w*h。"""
        return self.w * self.h

    @property
    def aspect_ratio(self) -> float:
        """归一化宽高比 w/h。"""
        return self.w / self.h if self.h > 0 else float("inf")

    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2)


@dataclass
class LabelParse:
    """一个 label 文件的解析结果。"""

    path: Path
    n_rows: int = 0
    blank_lines: int = 0
    boxes: list[BoxRecord] = field(default_factory=list)
    invalid: list[dict[str, Any]] = field(default_factory=list)
    empty: bool = False

    @property
    def classes(self) -> set[int]:
        return {box.cls for box in self.boxes}


def parse_label_line(line: str, line_no: int = 0) -> tuple[BoxRecord | None, str | None]:
    """解析一行 YOLO 标注，返回 (框, 错误原因)。"""
    parts = line.split()
    if len(parts) != 5:
        return None, f"字段数应为 5，实际 {len(parts)}"
    cls_token, cx_token, cy_token, w_token, h_token = parts
    try:
        cls_value = float(cls_token)
        if not cls_value.is_integer():
            return None, f"类别不是整数：{cls_token}"
        cls = int(cls_value)
    except ValueError:
        return None, f"类别不是数字：{cls_token}"
    if not 0 <= cls < NUM_CLASSES:
        return None, f"类别超出 [0, {NUM_CLASSES - 1}]：{cls}"
    try:
        cx, cy, w, h = (float(v) for v in (cx_token, cy_token, w_token, h_token))
    except ValueError:
        return None, "坐标不是数字"
    if not all(math.isfinite(v) for v in (cx, cy, w, h)):
        return None, "坐标含 NaN/Inf"
    if w <= 0 or h <= 0:
        return None, "宽或高不为正"
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        return None, f"中心点不在 [0,1]：cx={cx:.4f}, cy={cy:.4f}"
    if w > 2.0 or h > 2.0:
        return None, f"宽或高异常：w={w:.4f}, h={h:.4f}"
    return BoxRecord("", cls, cx, cy, w, h, line_no), None


def parse_label_file(path: Path, stem: str | None = None) -> LabelParse:
    """解析 label 文件；空文件不算错误，但会被标记 ``empty``。"""
    stem = stem if stem is not None else path.stem
    parse = LabelParse(path=path)
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        parse.invalid.append({"line_no": 0, "line": "", "reason": f"无法读取：{exc}"})
        return parse
    parse.empty = not text.strip()
    if parse.empty:
        return parse
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            parse.blank_lines += 1
            continue
        parse.n_rows += 1
        box, reason = parse_label_line(line, line_no)
        if box is None:
            parse.invalid.append({"line_no": line_no, "line": line, "reason": reason})
        else:
            box.stem = stem
            parse.boxes.append(box)
    return parse


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    """返回 p0/p1/p5/p25/p50/p75/p95/p99/p100 + mean。"""
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    result: dict[str, float] = {}
    for q in (0, 1, 5, 25, 50, 75, 95, 99, 100):
        result[f"p{q}"] = float(np.percentile(arr, q))
    result["mean"] = float(arr.mean())
    return result


def compute_label_stats(parses: dict[str, LabelParse], class_names: Sequence[str] = CLASS_NAMES) -> dict[str, Any]:
    """根据解析结果计算类别、框面积、宽高比、越界与重复框统计。"""
    boxes: list[BoxRecord] = [box for parse in parses.values() for box in parse.boxes]
    per_class: dict[str, dict[str, Any]] = {}
    for cls, name in enumerate(class_names):
        cls_boxes = [box for box in boxes if box.cls == cls]
        per_class[str(cls)] = {
            "name": name,
            "instances": len(cls_boxes),
            "images": len({box.stem for box in cls_boxes}),
        }

    per_image_counts = {stem: len(parse.boxes) for stem, parse in parses.items()}
    counts = list(per_image_counts.values())
    histogram: Counter[str] = Counter()
    for count in counts:
        if count == 0:
            histogram["0"] += 1
        elif count <= 3:
            histogram["1-3"] += 1
        elif count <= 7:
            histogram["4-7"] += 1
        else:
            histogram["8+"] += 1

    out_of_bounds: list[dict[str, Any]] = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy()
        if x1 < -EPS or y1 < -EPS or x2 > 1 + EPS or y2 > 1 + EPS:
            out_of_bounds.append(
                {
                    "stem": box.stem,
                    "cls": box.cls,
                    "line_no": box.line_no,
                    "xyxy": [round(v, 6) for v in (x1, y1, x2, y2)],
                }
            )

    # 同图同类、IoU > 0.9 的框对视为重复
    grouped: dict[tuple[str, int], list[BoxRecord]] = {}
    for box in boxes:
        grouped.setdefault((box.stem, box.cls), []).append(box)
    duplicate_pairs: list[dict[str, Any]] = []
    for (stem, cls), group in grouped.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                iou = _iou_xyxy(group[i].xyxy(), group[j].xyxy())
                if iou > 0.9:
                    duplicate_pairs.append(
                        {
                            "stem": stem,
                            "cls": cls,
                            "lines": [group[i].line_no, group[j].line_no],
                            "iou": round(iou, 4),
                        }
                    )

    invalid_total = sum(len(parse.invalid) for parse in parses.values())
    invalid_samples: list[dict[str, Any]] = []
    for parse in parses.values():
        for item in parse.invalid:
            invalid_samples.append({"file": _posix(parse.path), **item})
    empty_images = sum(1 for parse in parses.values() if parse.empty)

    return {
        "n_images": len(parses),
        "n_boxes": len(boxes),
        "empty_images": empty_images,
        "per_class": per_class,
        "boxes_per_image": {
            "count": len(counts),
            "min": min(counts) if counts else 0,
            "mean": round(float(np.mean(counts)), 4) if counts else 0.0,
            "median": float(np.median(counts)) if counts else 0.0,
            "max": max(counts) if counts else 0,
            "histogram": dict(sorted(histogram.items())),
        },
        "area": _quantiles([box.area for box in boxes]),
        "aspect_ratio": _quantiles([box.aspect_ratio for box in boxes]),
        "out_of_bounds": {"count": len(out_of_bounds), "samples": _capped(out_of_bounds)},
        "duplicate_boxes": {
            "count": len(duplicate_pairs),
            "threshold_iou": 0.9,
            "samples": _capped(duplicate_pairs),
        },
        "invalid_rows": {"count": invalid_total, "samples": _capped(invalid_samples, 50)},
    }


def _audit_resolution(
    split_files: SplitFiles,
    sample: int,
    rng: random.Random,
) -> dict[str, Any]:
    """抽样（或全量）比对三模态分辨率、通道数与 dtype。"""
    paired = split_files.paired_stems
    if 0 < sample < len(paired):
        stems = sorted(rng.sample(paired, sample), key=str.lower)
        mode = f"sample:{sample}"
    else:
        stems = paired
        mode = "full"

    mismatches: list[dict[str, Any]] = []
    unreadable: list[dict[str, str]] = []
    channels: dict[str, Counter[str]] = {m: Counter() for m in MODALITY_ALIASES}
    dtypes: dict[str, Counter[str]] = {m: Counter() for m in MODALITY_ALIASES}
    shape_ref: dict[str, tuple[int, int]] = {}
    checked = 0
    for stem in stems:
        checked += 1
        shapes: dict[str, list[int]] = {}
        for modality in MODALITY_ALIASES:
            path = split_files.files[stem].get(modality)
            if path is None:
                continue
            image = imread_unicode(path)
            if image is None:
                unreadable.append({"stem": stem, "modality": modality, "file": _posix(path)})
                continue
            height, width = int(image.shape[0]), int(image.shape[1])
            channel = 1 if image.ndim == 2 else int(image.shape[2])
            shapes[modality] = [height, width, channel]
            channels[modality][str(channel)] += 1
            dtypes[modality][str(image.dtype)] += 1
            if modality == "visible":
                shape_ref[stem] = (height, width)
        ref = shape_ref.get(stem)
        if ref is not None and any((s[0], s[1]) != ref for s in shapes.values()):
            mismatches.append({"stem": stem, "sizes": shapes})

    return {
        "mode": mode,
        "checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": _capped(mismatches),
        "unreadable_count": len(unreadable),
        "unreadable": _capped(unreadable),
        "channel_histogram": {k: dict(sorted(v.items())) for k, v in channels.items()},
        "dtype_histogram": {k: dict(sorted(v.items())) for k, v in dtypes.items()},
    }


def _audit_split(
    layout: ModalityLayout,
    sample: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, LabelParse]]:
    split_files = _collect_split_files(layout)
    paired = split_files.paired_stems
    all_stems = split_files.stems

    missing: dict[str, list[str]] = {}
    for modality in MODALITY_ALIASES:
        missing[modality] = [
            stem for stem in all_stems if modality not in split_files.files[stem]
        ]

    ext_mismatch: list[dict[str, Any]] = []
    for stem in all_stems:
        suffixes = {path.suffix.lower() for path in split_files.files[stem].values()}
        if len(suffixes) > 1:
            ext_mismatch.append(
                {
                    "stem": stem,
                    "extensions": {m: p.suffix for m, p in sorted(split_files.files[stem].items())},
                }
            )

    unpaired: dict[str, list[str]] = {}
    for modality in MODALITY_ALIASES:
        unpaired[modality] = [
            path.name
            for stem, mods in split_files.files.items()
            for m, path in mods.items()
            if m == modality and stem not in paired
        ]
    unpaired_total = sum(len(v) for v in unpaired.values())

    # 标签索引与解析
    label_index: dict[str, Path] = {}
    orphan_labels: list[str] = []
    if layout.labels is not None and layout.labels.is_dir():
        for path in sorted(layout.labels.iterdir(), key=lambda p: p.name.lower()):
            if path.is_file() and path.suffix.lower() == ".txt":
                label_index.setdefault(path.stem, path)
        for stem in label_index:
            if stem not in split_files.files:
                orphan_labels.append(label_index[stem].name)

    parses: dict[str, LabelParse] = {}
    missing_labels: list[str] = []
    empty_labels: list[str] = []
    for stem in paired:
        label_path = label_index.get(stem)
        if label_path is None:
            missing_labels.append(stem)
            continue
        parse = parse_label_file(label_path, stem=stem)
        parses[stem] = parse
        if parse.empty:
            empty_labels.append(stem)

    resolution = _audit_resolution(split_files, sample=sample, rng=random.Random(seed + 17))

    integrity = {
        "split_root": _posix(layout.root),
        "labels_dir": _posix(layout.labels) if layout.labels else None,
        "total_files": {
            modality: len([1 for mods in split_files.files.values() if modality in mods])
            for modality in MODALITY_ALIASES
        },
        "paired_stems": len(paired),
        "paired_stems_sample": _capped(paired),
        "unpaired_files": {
            "count": unpaired_total,
            "by_modality": {k: len(v) for k, v in unpaired.items()},
            "samples": {k: _capped(v) for k, v in unpaired.items()},
        },
        "missing_modalities": {k: {"count": len(v), "samples": _capped(v)} for k, v in missing.items()},
        "extension_mismatch": {"count": len(ext_mismatch), "samples": _capped(ext_mismatch)},
        "duplicate_stems": {
            "count": len(split_files.duplicates),
            "samples": dict(list(split_files.duplicates.items())[:SAMPLE_CAP]),
        },
        "labels": {
            "label_files": len(label_index),
            "missing_label_files": {"count": len(missing_labels), "samples": _capped(missing_labels)},
            "empty_label_files": {"count": len(empty_labels), "samples": _capped(empty_labels)},
            "orphan_label_files": {"count": len(orphan_labels), "samples": _capped(orphan_labels)},
            "invalid_rows": {
                "count": sum(len(parse.invalid) for parse in parses.values()),
                "samples": _capped(
                    [
                        {"file": _posix(parse.path), **item}
                        for parse in parses.values()
                        for item in parse.invalid
                    ],
                    50,
                ),
            },
        },
        "resolution": resolution,
    }
    return integrity, parses


def audit_dataset(
    raw_root: str | Path,
    sample: int = 0,
    seed: int = 0,
    max_depth: int = 5,
) -> dict[str, Any]:
    """发现目录并做完整性审计；不写任何文件。

    返回字典包含 ``status``（ok / no_data）、``discovery``、``integrity``、
    ``labels``（标签统计）与 ``warnings``。
    """
    discovery = discover_modality_dirs(raw_root, max_depth=max_depth)
    report: dict[str, Any] = {
        "status": "ok" if discovery.layouts else "no_data",
        "raw_root": _posix(discovery.raw_root) if discovery.raw_root.exists() else str(discovery.raw_root),
        "discovery": discovery.as_dict(),
        "integrity": {},
        "labels": {},
        "warnings": list(discovery.warnings),
    }
    if not discovery.layouts:
        report["warnings"].append(
            "未找到同时包含 visible/infrared/depth（或 rgb/img 等别名）子目录的数据层；"
            "请确认 --raw 指向官方数据解压目录，或先用 mmd.synth 生成合成数据。"
        )
        return report

    for split, layout in sorted(discovery.layouts.items()):
        integrity, parses = _audit_split(layout, sample=sample, seed=seed)
        report["integrity"][split] = integrity
        if parses or layout.labels is not None:
            report["labels"][split] = compute_label_stats(parses)
    return report


# ---------------------------------------------------------------------------
# 训练/验证划分
# ---------------------------------------------------------------------------


@dataclass
class SplitItem:
    """参与划分的一张图。"""

    stem: str
    visible: Path
    classes: set[int]


def _load_train_items(layout: ModalityLayout) -> tuple[list[SplitItem], dict[str, Any]]:
    """读取 train 划分中可用的图片和类别集合。"""
    split_files = _collect_split_files(layout)
    paired = split_files.paired_stems
    label_index: dict[str, Path] = {}
    if layout.labels is not None and layout.labels.is_dir():
        for path in sorted(layout.labels.iterdir(), key=lambda p: p.name.lower()):
            if path.is_file() and path.suffix.lower() == ".txt":
                label_index.setdefault(path.stem, path)

    items: list[SplitItem] = []
    missing_labels: list[str] = []
    empty_labels: list[str] = []
    for stem in paired:
        label_path = label_index.get(stem)
        if label_path is None:
            missing_labels.append(stem)
            continue
        parse = parse_label_file(label_path, stem=stem)
        if parse.empty:
            empty_labels.append(stem)
        items.append(
            SplitItem(
                stem=stem,
                visible=split_files.visible_path(stem),
                classes={box.cls for box in parse.boxes},
            )
        )
    info = {
        "paired_stems": len(paired),
        "usable_images": len(items),
        "missing_label_files": {"count": len(missing_labels), "samples": _capped(missing_labels)},
        "empty_label_files": {"count": len(empty_labels), "samples": _capped(empty_labels)},
    }
    return items, info


def select_split(
    items: Sequence[SplitItem],
    val_ratio: float = 0.2,
    seed: int = 0,
) -> tuple[list[SplitItem], list[SplitItem], dict[str, Any]]:
    """可复现地划分 train/val，并尽量让 val 覆盖数据集中出现的全部类别。

    覆盖优先于比例：若为了覆盖稀有类需要更多验证图，val 会略大于 ``val_ratio``。
    """
    if not 0.0 <= val_ratio <= 1.0:
        raise ValueError(f"val_ratio 必须在 [0, 1] 内，收到 {val_ratio}")
    ordered = sorted(items, key=lambda item: (item.visible.as_posix().lower(), item.visible.name))
    n = len(ordered)
    if n == 0:
        return [], [], {
            "n_total": 0,
            "n_train": 0,
            "n_val": 0,
            "val_target": 0,
            "classes_in_val": [],
            "missing_classes_in_val": [],
            "note": "没有可用图片",
        }

    val_target = int(round(n * val_ratio))
    val_target = max(1, min(n - 1, val_target)) if n > 1 else 1
    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)
    order_index = {id(item): idx for idx, item in enumerate(shuffled)}

    class_freq: Counter[int] = Counter()
    for item in ordered:
        class_freq.update(item.classes)
    present_classes = sorted(c for c in class_freq if class_freq[c] > 0)

    val_set: set[int] = set()
    uncovered = set(present_classes)
    max_val = max(1, n - 1)
    # 1) 贪心集合覆盖：优先挑能补最多未覆盖类别的图
    while uncovered and len(val_set) < max_val:
        best_index: int | None = None
        best_score: tuple[int, int, int] | None = None
        for item in shuffled:
            key = id(item)
            if key in val_set:
                continue
            gain = len(item.classes & uncovered)
            if gain == 0:
                continue
            score = (gain, -len(item.classes), -order_index[key])
            if best_score is None or score > best_score:
                best_score = score
                best_index = key
        if best_index is None:
            break
        chosen = next(item for item in shuffled if id(item) == best_index)
        val_set.add(best_index)
        uncovered -= chosen.classes

    # 2) 补足到目标比例
    for item in shuffled:
        if len(val_set) >= val_target:
            break
        if id(item) not in val_set:
            val_set.add(id(item))

    val = [item for item in shuffled if id(item) in val_set]
    train = [item for item in shuffled if id(item) not in val_set]
    # 极端情况下（n=1 或比例=1）保证两边都非空
    if not train and len(val) > 1:
        train.append(val.pop())
    if not val and train:
        val.append(train.pop())

    val_classes = sorted(set().union(*(item.classes for item in val)) if val else set())
    missing_in_val = sorted(set(present_classes) - set(val_classes))
    note = ""
    if len(val) > val_target:
        note = f"为保证 {len(present_classes)} 类覆盖，val 从 {val_target} 扩到 {len(val)} 张"
    if missing_in_val:
        note = (note + "；" if note else "") + f"数据集中缺类或样本过少：{missing_in_val}"

    info = {
        "seed": seed,
        "val_ratio": val_ratio,
        "n_total": n,
        "n_train": len(train),
        "n_val": len(val),
        "val_target": val_target,
        "classes_in_dataset": present_classes,
        "classes_in_val": val_classes,
        "missing_classes_in_val": missing_in_val,
        "note": note,
    }
    return train, val, info


def _write_path_list(path: Path, items: Sequence[SplitItem]) -> None:
    """每行一个 visible 图像的绝对路径（正斜杠）。"""
    text = "".join(f"{_posix(item.visible)}\n" for item in items)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _yaml_scalar(value: str) -> str:
    """路径一般无需引号；含空格/井号等字符时退化为 JSON 字符串（合法 YAML）。"""
    if any(ch in value for ch in (" ", "\t", "#", "'", '"', "\n")):
        return json.dumps(value, ensure_ascii=False)
    return value


def build_dataset_yaml(
    dataset_root: Path,
    train_list: Path,
    val_list: Path,
    test_dir: Path | None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> str:
    """手写 ultralytics 数据集 yaml，path 使用绝对路径、names 保持内联可读格式。"""
    names = ", ".join(f"{idx}: {name}" for idx, name in enumerate(class_names))
    lines = [
        "# 由 mmd.prepare 自动生成：train/val 为绝对路径列表，path 仅作为数据集根目录参考",
        f"path: {_yaml_scalar(_posix(dataset_root))}",
        f"train: {_yaml_scalar(_posix(train_list))}",
        f"val: {_yaml_scalar(_posix(val_list))}",
    ]
    if test_dir is not None:
        lines.append(f"test: {_yaml_scalar(_posix(test_dir))}")
    lines += [
        "channels: 7",
        f"nc: {len(class_names)}",
        f"names: {{{names}}}",
        "",
    ]
    return "\n".join(lines)


def _print_discovery(report: dict[str, Any]) -> None:
    discovery = report["discovery"]
    print("[1/4] 目录自动发现")
    print(f"      raw = {discovery['raw_root']}")
    if not discovery["splits"]:
        for warning in report["warnings"]:
            print(f"      [警告] {warning}")
        return
    for split, info in discovery["splits"].items():
        print(f"      {split:<5} root={info['root']}")
        for modality, path in info["modalities"].items():
            print(f"            {modality:<8} -> {path}")
        print(f"            labels   -> {info['labels']}")
        print(f"            图片数   -> {info['n_visible_images']}")
    for warning in report["warnings"]:
        print(f"      [警告] {warning}")


def _print_integrity(report: dict[str, Any]) -> None:
    print("\n[2/4] 完整性校验")
    for split, integrity in report["integrity"].items():
        labels = integrity["labels"]
        resolution = integrity["resolution"]
        print(f"      [{split}] 三模态齐全 {integrity['paired_stems']} 组")
        missing = {k: v["count"] for k, v in integrity["missing_modalities"].items() if v["count"]}
        print(f"            缺失模态文件：{missing if missing else '无'}")
        print(f"            未配对/多余文件：{integrity['unpaired_files']['count']}")
        print(f"            扩展名不一致：{integrity['extension_mismatch']['count']}")
        print(
            f"            分辨率抽检：{resolution['mode']}，检查 {resolution['checked']} 组，"
            f"不一致 {resolution['mismatch_count']}"
        )
        print(
            f"            标签缺失 {labels['missing_label_files']['count']}，"
            f"空标签 {labels['empty_label_files']['count']}，"
            f"非法行 {labels['invalid_rows']['count']}"
        )


def _print_label_stats(report: dict[str, Any]) -> None:
    stats = report["labels"].get("train")
    print("\n[3/4] 标签统计（train）")
    if not stats:
        print("      无可用标签统计")
        return
    print(f"      图片 {stats['n_images']}，框 {stats['n_boxes']}，空图 {stats['empty_images']}")
    print("      类别                 实例数   图片数")
    for cls, info in stats["per_class"].items():
        print(f"      {cls:>2} {info['name']:<16} {info['instances']:>7} {info['images']:>8}")
    area = stats["area"]
    if area:
        print(f"      框面积(w*h) p50={area['p50']:.5f} p95={area['p95']:.5f} p99={area['p99']:.5f}")
    ratio = stats["aspect_ratio"]
    if ratio:
        print(f"      宽高比(w/h) p5={ratio['p5']:.3f} p50={ratio['p50']:.3f} p95={ratio['p95']:.3f}")
    print(f"      越界框 {stats['out_of_bounds']['count']}，重复框(IoU>0.9) {stats['duplicate_boxes']['count']}")


def _print_split(report: dict[str, Any]) -> None:
    split = report.get("split")
    print("\n[4/4] 数据划分")
    if not split:
        print("      未生成划分（缺少 train 数据或标签）")
        return
    print(f"      seed={split['seed']} val_ratio={split['val_ratio']}")
    print(f"      train {split['n_train']} 张 -> {report.get('outputs', {}).get('train_list', '')}")
    print(f"      val   {split['n_val']} 张 -> {report.get('outputs', {}).get('val_list', '')}")
    print(f"      val 覆盖类别：{split['classes_in_val']}")
    if split["missing_classes_in_val"]:
        print(f"      [警告] val 未覆盖类别：{split['missing_classes_in_val']}")
    if split["note"]:
        print(f"      [提示] {split['note']}")


def run_prepare(
    raw_root: str | Path = "data/raw",
    out_dir: str | Path = "data/work",
    val_ratio: float = 0.2,
    seed: int = 0,
    sample: int = 0,
    max_depth: int = 5,
) -> dict[str, Any]:
    """完整流程：发现 -> 审计 -> 统计 -> 划分 -> 写 report.json / train.txt / val.txt / yaml。"""
    started = time.perf_counter()
    audit = audit_dataset(raw_root, sample=sample, seed=seed, max_depth=max_depth)
    if audit["status"] != "ok":
        print("[提示] " + audit["warnings"][-1])
        print("[提示] 未生成任何输出文件，脚本正常退出。")
        return audit

    report = audit
    report["class_names"] = {str(i): name for i, name in enumerate(CLASS_NAMES)}
    _print_discovery(report)

    warnings = list(report.get("warnings", []))
    for split, integrity in report["integrity"].items():
        missing = {k: v["count"] for k, v in integrity["missing_modalities"].items() if v["count"]}
        if missing:
            warnings.append(f"{split} 存在缺失模态：{missing}")
        if integrity["extension_mismatch"]["count"]:
            warnings.append(f"{split} 存在扩展名不一致：{integrity['extension_mismatch']['count']} 组")
        if integrity["resolution"]["mismatch_count"]:
            warnings.append(f"{split} 存在分辨率不一致：{integrity['resolution']['mismatch_count']} 组")
        if integrity["labels"]["missing_label_files"]["count"]:
            warnings.append(f"{split} 存在缺失标签文件：{integrity['labels']['missing_label_files']['count']} 张")

    _print_integrity(report)
    _print_label_stats(report)

    out_path = Path(out_dir)
    outputs: dict[str, str] = {}
    train_info = report["discovery"]["splits"].get("train")
    if train_info is not None:
        layout = ModalityLayout(
            split="train",
            root=Path(train_info["root"]),
            modalities={k: Path(v) for k, v in train_info["modalities"].items()},
            labels=Path(train_info["labels"]) if train_info["labels"] else None,
        )
        items, items_info = _load_train_items(layout)
        report["split_inputs"] = items_info
        if items_info["missing_label_files"]["count"]:
            warnings.append(
                f"train 有 {items_info['missing_label_files']['count']} 张图缺标签，已从划分中排除。"
            )
        if items:
            train_items, val_items, split_info = select_split(items, val_ratio=val_ratio, seed=seed)
            split_info["excluded_missing_labels"] = items_info["missing_label_files"]["count"]
            report["split"] = split_info

            out_path.mkdir(parents=True, exist_ok=True)
            train_list = out_path / "train.txt"
            val_list = out_path / "val.txt"
            _write_path_list(train_list, train_items)
            _write_path_list(val_list, val_items)

            test_info = report["discovery"]["splits"].get("test")
            dataset_root = Path(report["discovery"]["dataset_root"])
            if test_info is not None:
                test_dir = Path(test_info["modalities"]["visible"])
            else:
                test_dir = dataset_root / "Test1000" / "visible"
                warnings.append(f"未发现 Test1000，test 字段写为预期路径：{_posix(test_dir)}")

            yaml_path = out_path / "mmd2026.yaml"
            yaml_path.write_text(
                build_dataset_yaml(dataset_root, train_list, val_list, test_dir),
                encoding="utf-8",
                newline="\n",
            )
            outputs = {
                "train_list": _posix(train_list),
                "val_list": _posix(val_list),
                "yaml": _posix(yaml_path),
                "report": _posix(out_path / "report.json"),
            }
            if split_info["missing_classes_in_val"]:
                warnings.append(
                    f"val 未能覆盖类别 {split_info['missing_classes_in_val']}"
                    "（数据集中该类图片过少或缺失）。"
                )
        else:
            warnings.append("train 没有可用带标签图片，跳过划分。")
    else:
        warnings.append("未发现 train 划分，跳过划分。")

    report["warnings"] = warnings
    report["duration_sec"] = round(time.perf_counter() - started, 3)
    report["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["outputs"] = outputs
    out_path.mkdir(parents=True, exist_ok=True)
    report_path = out_path / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    _print_split(report)
    print(f"\n[完成] 用时 {report['duration_sec']}s，报告：{_posix(report_path)}")
    if report["warnings"]:
        print(f"[警告] 共 {len(report['warnings'])} 条，详见 report.json 的 warnings 字段。")
    return report


def _configure_stdout() -> None:
    """输出被重定向到管道/文件时统一用 UTF-8，避免 Windows 控制台代码页把中文写成乱码。"""
    stream = sys.stdout
    if not getattr(stream, "isatty", lambda: False)():
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        description="mmd2026 数据准备：自动发现三模态目录、完整性审计、标签统计与 train/val 划分。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw", default="data/raw", help="官方原始数据根目录")
    parser.add_argument("--out", default="data/work", help="输出目录（report.json/train.txt/val.txt/mmd2026.yaml）")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例，覆盖稀有类时可能自动增大")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，固定后划分可复现")
    parser.add_argument("--sample", type=int, default=0, help="分辨率抽检张数，0 表示全量检查")
    parser.add_argument("--max-depth", type=int, default=5, help="目录自动发现的最大递归深度")
    args = parser.parse_args(argv)

    if not 0.0 <= args.val_ratio <= 1.0:
        parser.error("--val-ratio 必须在 [0, 1] 内")
    if args.sample < 0:
        parser.error("--sample 不能为负数")

    report = run_prepare(
        Path(args.raw),
        Path(args.out),
        val_ratio=args.val_ratio,
        seed=args.seed,
        sample=args.sample,
        max_depth=args.max_depth,
    )
    # 没有真实数据时也以 0 退出，方便流水线继续；详情见控制台提示
    return 0 if report["status"] in {"ok", "no_data"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
