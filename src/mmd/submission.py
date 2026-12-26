"""提交文件生成与校验（mmd2026 目标检测竞赛）。

本模块负责三件事：
1. 把模型输出规范化为竞赛要求的框（``sanitize_predictions``）；
2. 为每张测试图写同名 txt 并自检数量（``write_results``）；
3. 打包 results.zip 并独立校验（``pack_results`` / ``audit_zip``）。

坐标约定（重要）：
    本模块所有 API 的 ``boxes`` 都是**已归一化**的 ``cx, cy, w, h``（中心点 + 宽高）。
    从模型原始 xyxy 输出到该格式的转换由调用方完成，本模块不做格式猜测。

竞赛硬约束：
    - 每张测试图必须有同名 .txt；无目标写 0 字节空文件；
    - 每行 ``class_id cx cy w h confidence``，class_id 为 0..11 整数，
      cx/cy/w/h/conf 均在 [0, 1] 内且 w/h > 0；
    - 每图最多 100 个框，按 confidence 降序截断；
    - 所有 txt 直接位于 results.zip 根目录，压缩包名必须为 results.zip。
"""

from __future__ import annotations

import math
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

CLASS_NAMES = {
    0: "person",
    1: "boat",
    2: "animal",
    3: "seat",
    4: "sign",
    5: "bicycle",
    6: "car",
    7: "ball",
    8: "light",
    9: "garbage can",
    10: "uav",
    11: "tricycle",
}
MAX_BOXES = 100

NUM_CLASSES = len(CLASS_NAMES)

# 坐标判定阈值：轻度越界一律 clamp，只有“明显非法”才丢弃。
MIN_SIZE = 1e-6          # w/h 的下限；同时保证 "%.6f" 不会打印成 0.000000
MAX_SIZE = 2.0           # 宽或高超过 2 倍图幅，视为尺寸严重异常
MAX_CENTER_DEV = 0.5     # 中心点偏离 [0,1] 超过 0.5，视为中心严重越界

_EPS = 1e-9
_FIXED_DECIMALS = 6
_BAD_STEM_CHARS = frozenset('<>:"/\\|?*')
_RESERVED_STEM_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_INT_RE = re.compile(r"[+-]?\d+")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")

# 统计 dict 的字段说明（sanitize_predictions 返回）：
#   n_input        输入框数
#   n_valid        通过合法性检查的框数（截断前）
#   n_kept         最终保留（截断后）的框数
#   n_dropped      因非法被丢弃的框数
#   n_truncated    因超过 max_boxes 被截断的框数
#   n_clamped      有效框中被 clamp 过坐标/尺寸的框数（截断前统计）
#   n_conf_clamped confidence 被 clamp 到 [0,1] 的框数
#   max_boxes      本次生效的上限
#   drop_reasons   {"nan_inf": n, "bad_class": n, "bad_size": n, "out_of_image": n}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _as_box_array(boxes: Any) -> np.ndarray:
    """把输入统一成 (N, 4) float64；空输入统一成 (0, 4)。"""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if arr.ndim == 1:
        if arr.size % 4 != 0:
            raise ValueError(f"boxes 展平后长度 {arr.size} 不是 4 的倍数")
        arr = arr.reshape(-1, 4)
    elif arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(
            f"boxes 形状必须为 (N,4) 归一化 cx,cy,w,h，实际为 {arr.shape}"
        )
    return arr


def _as_vector(values: Any, name: str, n: int) -> np.ndarray:
    """把 confs/classes 统一成 (N,) float64，并校验长度。"""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != n:
        raise ValueError(f"{name} 长度 {arr.size} 与 boxes 行数 {n} 不一致")
    return arr


def _check_stem(raw: Any) -> str:
    """校验单个“图主文件名”：必须是纯文件名，不能带路径、不能是 Windows 非法名。"""
    stem = str(raw)
    if not stem:
        raise ValueError("stem 不能为空字符串")
    if stem in (".", ".."):
        raise ValueError(f"非法 stem: {stem!r}")
    if "/" in stem or "\\" in stem:
        raise ValueError(f"stem 只能是文件名，不能含路径分隔符: {stem!r}")
    if any(ch in _BAD_STEM_CHARS for ch in stem):
        raise ValueError(f"stem 含 Windows 非法字符: {stem!r}")
    if any(ord(ch) < 32 for ch in stem):
        raise ValueError(f"stem 含控制字符: {stem!r}")
    if stem.endswith((" ", ".")):
        # Windows 会静默去掉结尾的空格/点，导致“写出的文件名”与期望不一致。
        raise ValueError(f"stem 不能以空格或点结尾（Windows 会截断）: {stem!r}")
    if stem.split(".", 1)[0].upper() in _RESERVED_STEM_NAMES:
        raise ValueError(f"stem 是 Windows 保留设备名: {stem!r}")
    return stem


def _stem_input(value: Any) -> Iterable[Any]:
    """允许调用方误把单个 str/Path 当成列表传入。"""
    if isinstance(value, (str, Path)):
        return [value]
    return value


def _unique_stems(stems: Iterable[Any]) -> list[str]:
    """校验并去重大小写（Windows 文件名不区分大小写，A/a 会互相覆盖）。"""
    out: list[str] = []
    seen: dict[str, str] = {}
    for raw in _stem_input(stems):
        stem = _check_stem(raw)
        key = stem.casefold()
        if key in seen:
            raise ValueError(
                f"stem 重复（Windows 下不区分大小写）: {seen[key]!r} 与 {stem!r}"
            )
        seen[key] = stem
        out.append(stem)
    return out


def _normalize_expected(expected_stems: Any | None) -> list[str]:
    """把“期望的 stem 列表”规范化为纯 stem（容忍误传 .txt 或完整路径）。"""
    if expected_stems is None:
        return []
    out: list[str] = []
    for raw in _stem_input(expected_stems):
        name = str(raw)
        if name.lower().endswith(".txt"):
            name = name[:-4]
        name = Path(name).name
        out.append(name)
    return out


def _is_nested_name(name: str) -> bool:
    """zip 条目名是否是嵌套路径 / 绝对路径。"""
    return (
        "/" in name
        or "\\" in name
        or name.startswith("/")
        or bool(_DRIVE_RE.match(name))
    )


def _format_row(row: np.ndarray) -> str:
    """把一行 [cls,cx,cy,w,h,conf] 格式化为提交文本行（不含换行）。"""
    cls_id = int(round(float(row[0])))
    cx, cy, w, h, conf = (float(v) for v in row[1:6])
    return (
        f"{cls_id} {cx:.{_FIXED_DECIMALS}f} {cy:.{_FIXED_DECIMALS}f} "
        f"{w:.{_FIXED_DECIMALS}f} {h:.{_FIXED_DECIMALS}f} "
        f"{conf:.{_FIXED_DECIMALS}f}"
    )


def _as_prediction_array(value: Any, stem: str) -> np.ndarray:
    """校验 pred_dict[stem] 的形状为 (N,6)。"""
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 6), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(
            f"pred_dict[{stem!r}] 形状必须为 (N,6) [cls,cx,cy,w,h,conf]，"
            f"实际为 {arr.shape}"
        )
    return arr


# ---------------------------------------------------------------------------
# 1. 规范化预测
# ---------------------------------------------------------------------------


def sanitize_predictions(
    boxes: np.ndarray,
    confs: np.ndarray,
    classes: np.ndarray,
    max_boxes: int = MAX_BOXES,
) -> tuple[np.ndarray, dict]:
    """把模型输出规范化为提交格式，返回 ``(N,6) [cls,cx,cy,w,h,conf]`` 与统计。

    参数
    ----
    boxes : (N,4)
        归一化 ``cx, cy, w, h``（调用方负责从 xyxy 转换）。
    confs : (N,)
        置信度。
    classes : (N,)
        类别 id；必须是非负整数且 < 12。
    max_boxes : int
        每图保留的最大框数，默认 100。

    丢弃（明显非法，不可修复）
    --------------------------
    - 任一字段 NaN / Inf；
    - class_id 不是整数、或不在 0..11；
    - w <= 0 或 h <= 0；w/h > 2（尺寸严重异常）；
    - 框完全落在图像外，或中心偏离 [0,1] 超过 0.5（严重越界）。

    clamp（轻度越界，修复而不丢弃）
    -------------------------------
    - cx/cy 超出 [0,1]、框角点越出图像：把角点夹到 [0,1] 后反算中心/宽高；
    - w/h 超过 1：夹到 1，并重新把中心调整到框内；
    - w/h 过小：抬到 MIN_SIZE=1e-6（避免打印成 0.000000）；
    - confidence 超出 [0,1]：夹到 [0,1]。

    输出按 confidence 降序（稳定排序），最多 ``max_boxes`` 行。
    """
    box_arr = _as_box_array(boxes)
    n = box_arr.shape[0]
    conf_arr = _as_vector(confs, "confs", n)
    cls_arr = _as_vector(classes, "classes", n)

    if max_boxes is None:  # 便于调用方显式表示“用默认值”
        max_boxes = MAX_BOXES
    max_boxes = int(max_boxes)
    if max_boxes < 0:
        raise ValueError(f"max_boxes 必须 >= 0，实际为 {max_boxes}")

    stats: dict[str, Any] = {
        "n_input": int(n),
        "n_valid": 0,
        "n_kept": 0,
        "n_dropped": 0,
        "n_truncated": 0,
        "n_clamped": 0,
        "n_conf_clamped": 0,
        "max_boxes": max_boxes,
        "drop_reasons": {
            "nan_inf": 0,
            "bad_class": 0,
            "bad_size": 0,
            "out_of_image": 0,
        },
    }
    if n == 0:
        return np.zeros((0, 6), dtype=np.float64), stats

    cx = box_arr[:, 0]
    cy = box_arr[:, 1]
    w = box_arr[:, 2]
    h = box_arr[:, 3]

    with np.errstate(invalid="ignore", over="ignore"):
        finite = (
            np.isfinite(cx)
            & np.isfinite(cy)
            & np.isfinite(w)
            & np.isfinite(h)
            & np.isfinite(conf_arr)
            & np.isfinite(cls_arr)
        )
        cls_ok = (
            np.isfinite(cls_arr)
            & (cls_arr == np.floor(cls_arr))
            & (cls_arr >= 0)
            & (cls_arr <= NUM_CLASSES - 1)
        )
        size_ok = (w > 0) & (h > 0) & (w <= MAX_SIZE) & (h <= MAX_SIZE)

        x1 = cx - w / 2.0
        x2 = cx + w / 2.0
        y1 = cy - h / 2.0
        y2 = cy + h / 2.0
        fully_outside = (x2 <= 0) | (x1 >= 1) | (y2 <= 0) | (y1 >= 1)
        center_far = (
            (cx < -MAX_CENTER_DEV)
            | (cx > 1 + MAX_CENTER_DEV)
            | (cy < -MAX_CENTER_DEV)
            | (cy > 1 + MAX_CENTER_DEV)
        )
        geometry_ok = ~(fully_outside | center_far)

    # 按优先级归类丢弃原因，保证每行只记一种原因。
    drop_nan = ~finite
    drop_class = finite & ~cls_ok
    drop_size = finite & cls_ok & ~size_ok
    drop_geom = finite & cls_ok & size_ok & ~geometry_ok
    keep = finite & cls_ok & size_ok & geometry_ok

    stats["drop_reasons"] = {
        "nan_inf": int(drop_nan.sum()),
        "bad_class": int(drop_class.sum()),
        "bad_size": int(drop_size.sum()),
        "out_of_image": int(drop_geom.sum()),
    }
    stats["n_dropped"] = int(n - keep.sum())

    idx = np.flatnonzero(keep)
    stats["n_valid"] = int(idx.size)
    if idx.size == 0:
        return np.zeros((0, 6), dtype=np.float64), stats

    kcx = cx[idx]
    kcy = cy[idx]
    kw = w[idx]
    kh = h[idx]

    # 先按角点夹到图像内，再反算中心与宽高，保证框不越界。
    ox1 = kcx - kw / 2.0
    ox2 = kcx + kw / 2.0
    oy1 = kcy - kh / 2.0
    oy2 = kcy + kh / 2.0
    nx1 = np.clip(ox1, 0.0, 1.0)
    nx2 = np.clip(ox2, 0.0, 1.0)
    ny1 = np.clip(oy1, 0.0, 1.0)
    ny2 = np.clip(oy2, 0.0, 1.0)

    nw = nx2 - nx1
    nh = ny2 - ny1
    too_small = (nw < MIN_SIZE) | (nh < MIN_SIZE)
    nw = np.maximum(nw, MIN_SIZE)
    nh = np.maximum(nh, MIN_SIZE)

    ncx = (nx1 + nx2) / 2.0
    ncy = (ny1 + ny2) / 2.0
    # 尺寸被抬到 MIN_SIZE 时，中心可能贴边；再夹一次保证角点仍在图内。
    ncx = np.clip(ncx, nw / 2.0, 1.0 - nw / 2.0)
    ncy = np.clip(ncy, nh / 2.0, 1.0 - nh / 2.0)

    moved = (
        (np.abs(nx1 - ox1) > _EPS)
        | (np.abs(nx2 - ox2) > _EPS)
        | (np.abs(ny1 - oy1) > _EPS)
        | (np.abs(ny2 - oy2) > _EPS)
    )
    clamped = moved | too_small

    kconf = conf_arr[idx]
    nconf = np.clip(kconf, 0.0, 1.0)
    conf_clamped = np.abs(nconf - kconf) > _EPS

    # 稳定排序：conf 相同时保持输入顺序，便于复现。
    order = np.argsort(-nconf, kind="stable")
    n_truncated = max(0, int(order.size) - max_boxes)
    order = order[:max_boxes]

    out = np.empty((order.size, 6), dtype=np.float64)
    out[:, 0] = cls_arr[idx][order]
    out[:, 1] = ncx[order]
    out[:, 2] = ncy[order]
    out[:, 3] = nw[order]
    out[:, 4] = nh[order]
    out[:, 5] = nconf[order]

    stats["n_kept"] = int(order.size)
    stats["n_truncated"] = int(n_truncated)
    stats["n_clamped"] = int(clamped.sum())
    stats["n_conf_clamped"] = int(conf_clamped.sum())
    return out, stats


# ---------------------------------------------------------------------------
# 2. 写 txt
# ---------------------------------------------------------------------------


def write_results(
    pred_dict: dict[str, np.ndarray],
    image_stems: list[str],
    out_dir: Any,
    ensure_all: bool = True,
) -> dict:
    """为每张测试图写 ``<stem>.txt``，返回 ``{written, empty, missing, extra}``。

    参数
    ----
    pred_dict : dict[str, (N,6)]
        ``pred_dict[stem] -> [cls,cx,cy,w,h,conf]``（已规范化）。写入前会再做一次
        防御性 ``sanitize_predictions``，保证绝不写出非法行。
    image_stems : list[str]
        **必须**提交的图主文件名全集（纯文件名，不含扩展名）。
    out_dir : path-like
        输出目录，不存在会创建。
    ensure_all : bool
        True 时，对没有预测的 stem 写 0 字节空文件。

    returns
    -------
    {"written": 实际写入文件数, "empty": 其中空文件数,
     "missing": 写完后仍缺失的 stem, "extra": 目录中多出的 txt stem}
    """
    stems = _unique_stems(image_stems)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    predictions: dict[str, np.ndarray] = {}
    for raw_key, raw_value in pred_dict.items():
        key = _check_stem(raw_key)
        predictions[key] = _as_prediction_array(raw_value, key)

    written = 0
    empty = 0
    for stem in stems:
        arr = predictions.get(stem)
        lines: list[str] = []
        if arr is not None:
            normalized, _ = sanitize_predictions(arr[:, 1:5], arr[:, 5], arr[:, 0])
            lines = [_format_row(row) for row in normalized]
        elif not ensure_all:
            continue

        target = out_path / f"{stem}.txt"
        # UTF-8 无 BOM + 固定 LF：newline="\n" 禁止 Windows 自动写 CRLF。
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            if lines:
                fh.write("\n".join(lines))
                fh.write("\n")
        written += 1
        if not lines:
            empty += 1

    expected_names = {f"{stem}.txt" for stem in stems}
    actual_files = [p for p in out_path.glob("*.txt") if p.is_file()]
    missing = [stem for stem in stems if not (out_path / f"{stem}.txt").is_file()]
    extra = sorted(
        p.name[:-4] if p.name.lower().endswith(".txt") else p.name
        for p in actual_files
        if p.name not in expected_names
    )

    return {
        "written": int(written),
        "empty": int(empty),
        "missing": missing,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# 3. 打包与独立校验
# ---------------------------------------------------------------------------


def pack_results(
    txt_dir: Any, zip_path: Any, expected_stems: Sequence[str] | None = None
) -> str:
    """把 txt_dir 下所有 *.txt 打包成 results.zip，并立刻重新打开自检。

    校验项：条目数量、条目可读性（CRC）、是否有 0 字节条目、条目名是否
    与 expected_stems 一一对应、是否存在嵌套路径。
    0 字节条目是合法的（无目标图），只统计不报错。
    出现缺失/多余时抛 ``ValueError`` 并列出前 20 个。
    """
    txt_path = Path(txt_dir)
    zip_file = Path(zip_path)

    if zip_file.name != "results.zip":
        raise ValueError(
            f"压缩包命名必须为 results.zip，实际为 {zip_file.name!r}"
        )
    if not txt_path.is_dir():
        raise ValueError(f"txt_dir 不是目录: {txt_path}")

    all_txt = [p for p in txt_path.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
    bad_ext = [p.name for p in all_txt if p.suffix != ".txt"]
    if bad_ext:
        raise ValueError(f"存在扩展名不是小写 .txt 的文件: {bad_ext[:20]}")
    files = sorted(all_txt, key=lambda p: p.name)
    if not files:
        raise ValueError(f"txt_dir 下没有可打包的 .txt 文件: {txt_path}")

    expected = _normalize_expected(expected_stems)

    zip_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_file.with_name(zip_file.name + ".tmp")
    try:
        with zipfile.ZipFile(
            tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
        ) as zf:
            for path in files:
                # arcname 只取文件名，保证 txt 位于压缩包根目录。
                zf.write(path, arcname=path.name)
        os.replace(tmp_zip, zip_file)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    source_names = [p.name for p in files]
    source_sizes = {p.name: p.stat().st_size for p in files}

    problems: list[str] = []
    try:
        with zipfile.ZipFile(zip_file, "r") as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]

            if len(infos) != len(files):
                problems.append(f"条目数 {len(infos)} != txt 文件数 {len(files)}")
            if len(set(names)) != len(names):
                problems.append("存在重名条目")
            for info in infos:
                name = info.filename
                if info.is_dir():
                    problems.append(f"存在目录条目: {name!r}")
                    continue
                if _is_nested_name(name):
                    problems.append(f"条目不在根目录: {name!r}")
                if not name.lower().endswith(".txt"):
                    problems.append(f"条目不是 txt: {name!r}")
                if name in source_sizes and info.file_size != source_sizes[name]:
                    problems.append(
                        f"条目大小异常 {name!r}: zip 内 {info.file_size} 字节，"
                        f"源文件 {source_sizes[name]} 字节"
                    )
                try:
                    zf.read(info)
                except Exception as exc:  # noqa: BLE001 - 报告而不是崩溃
                    problems.append(f"条目不可读 {name!r}: {exc}")

            bad_crc = zf.testzip()
            if bad_crc is not None:
                problems.append(f"CRC 校验失败: {bad_crc!r}")

            missing = sorted(set(source_names) - set(names))
            extra = sorted(set(names) - set(source_names))
            if missing:
                problems.append(f"缺失条目 {len(missing)} 个，前 20: {missing[:20]}")
            if extra:
                problems.append(f"多余条目 {len(extra)} 个，前 20: {extra[:20]}")

            if expected_stems is not None:
                expected_set = set(expected)
                actual_set = {n[:-4] for n in names if n.lower().endswith(".txt")}
                exp_missing = sorted(expected_set - actual_set)
                exp_extra = sorted(actual_set - expected_set)
                if exp_missing:
                    problems.append(
                        f"缺少期望 stem {len(exp_missing)} 个，前 20: {exp_missing[:20]}"
                    )
                if exp_extra:
                    problems.append(
                        f"多出期望之外 stem {len(exp_extra)} 个，前 20: {exp_extra[:20]}"
                    )

            # 0 字节条目合法（无目标图）；其大小已在上面的“源文件大小比对”中核验。
    except zipfile.BadZipFile as exc:
        raise ValueError(f"打包后无法重新打开 {zip_file}: {exc}") from exc

    if problems:
        raise ValueError(
            f"打包自检失败（{zip_file}）:\n- " + "\n- ".join(problems)
        )

    return str(zip_file)


def audit_zip(zip_path: Any, expected_stems: Sequence[str] | None = None) -> dict:
    """独立校验 results.zip 是否符合提交规范（不调用 pack_results）。

    检查内容：
    - 文件存在、可作 zip 打开、条目可读；
    - 条目位于根目录（无嵌套/绝对路径/目录条目）；
    - 期望 stem 与实际 stem 一一对应（大小写不一致会给 warning）；
    - 每个 txt：UTF-8、六字段、class_id 为 0..11 整数、坐标/置信度范围、
      w/h > 0、NaN/Inf；
    - 空行忽略、多余空格忽略、科学计数法接受；
    - 空 txt 记入 n_empty，不算 bad_lines；
    - 超过 100 行只记 warning（评测方会截断），不算 error；
    - 统计出现的类别、confidence 最小/最大值。

    返回 dict 的 ok 仅由结构性错误决定（缺失/多余/嵌套/坏行/重复/不可读）；
    BOM、CRLF、超 100 行、角点越界等只进 warnings。
    """
    res: dict[str, Any] = {
        "ok": False,
        "n_entries": 0,
        "missing": [],
        "extra": [],
        "nested": [],
        "bad_lines": [],
        "n_empty": 0,
        "classes_used": {},
        "conf_min": 0.0,
        "conf_max": 0.0,
        "warnings": [],
    }
    warnings: list[str] = res["warnings"]
    bad_lines: list[tuple[str, int, str]] = res["bad_lines"]

    warn_cut = [0]

    def warn(message: str) -> None:
        if len(warnings) < 100:
            warnings.append(message)
        elif warn_cut[0] == 0:
            warnings.append("警告过多，后续省略。")
            warn_cut[0] = 1

    suppressed_bad = [0]

    def bad(name: str, lineno: int, reason: str) -> None:
        if len(bad_lines) < 50:
            bad_lines.append((name, lineno, reason))
        else:
            suppressed_bad[0] += 1

    path = Path(zip_path)
    if not path.is_file():
        warn(f"文件不存在: {path}")
        return res

    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        warn(f"无法作为 zip 打开: {exc}")
        return res

    classes_used: dict[int, int] = {}
    conf_min = math.inf
    conf_max = -math.inf
    n_empty = 0
    read_error = False
    duplicate = False

    with zf:
        infos = zf.infolist()
        file_infos = []
        nested: list[str] = []
        for info in infos:
            name = info.filename
            if info.is_dir() or name.endswith(("/", "\\")):
                nested.append(name)
                continue
            file_infos.append(info)
            if _is_nested_name(name):
                nested.append(name)
            if not name.isascii():
                warn(f"条目名含非 ASCII 字符（评测环境可能处理不一致）: {name!r}")

        res["n_entries"] = len(file_infos)
        res["nested"] = sorted(set(nested))

        # 先收集根目录 txt 条目（嵌套条目已计入 nested，不参与 stem 匹配）。
        entries: dict[str, zipfile.ZipInfo] = {}
        non_txt: list[str] = []
        for info in file_infos:
            name = info.filename
            if _is_nested_name(name):
                continue
            if not name.lower().endswith(".txt"):
                non_txt.append(name)
                warn(f"根目录存在非 txt 条目: {name!r}")
                continue
            if name[-4:] != ".txt":
                # 评测脚本若按 *.txt 匹配，大写 .TXT 会被漏掉，按结构错误处理。
                warn(f"扩展名不是小写 .txt: {name!r}")
                res["extra"].append(name)
            stem = name[:-4]
            if stem in entries:
                duplicate = True
                warn(f"重名条目: {name!r}")
                continue
            entries[stem] = info

        if non_txt:
            res["extra"].extend(sorted(non_txt))

        for stem, info in sorted(entries.items()):
            name = info.filename
            try:
                data = zf.read(info)
            except Exception as exc:  # noqa: BLE001 - 校验器应报告而不是崩溃
                read_error = True
                bad(name, 0, f"条目无法读取: {exc}")
                continue

            if data.startswith(b"\xef\xbb\xbf"):
                warn(f"{name}: 含 UTF-8 BOM（建议无 BOM 写出）")
            if b"\r\n" in data:
                warn(f"{name}: 含 CRLF（建议 LF）")

            try:
                if data.startswith((b"\xff\xfe", b"\xfe\xff")):
                    warn(f"{name}: 疑似 UTF-16 编码（建议 UTF-8）")
                    text = data.decode("utf-16")
                else:
                    text = data.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                bad(name, 0, f"不是有效的 UTF-8 文本: {exc}")
                continue

            nonempty = 0
            corner_bad = False
            for lineno, raw_line in enumerate(text.splitlines(), 1):
                line = raw_line.strip()
                if not line:
                    continue  # 空行忽略
                nonempty += 1
                parts = line.split()  # 自动处理多余空格 / tab
                if len(parts) != 6:
                    bad(name, lineno, f"字段数 {len(parts)}，应为 6")
                    continue

                cls_token = parts[0]
                if not _INT_RE.fullmatch(cls_token):
                    bad(name, lineno, f"class_id 不是整数: {cls_token!r}")
                    continue
                cls_id = int(cls_token)
                if cls_id < 0 or cls_id >= NUM_CLASSES:
                    bad(name, lineno, f"class_id 越界: {cls_id}")
                    continue

                try:
                    cx, cy, w, h, conf = (float(token) for token in parts[1:])
                except ValueError:
                    bad(name, lineno, "存在无法解析为浮点数的字段")
                    continue

                if not all(math.isfinite(v) for v in (cx, cy, w, h, conf)):
                    bad(name, lineno, "存在 NaN 或 Inf")
                    continue
                if not (0.0 <= cx <= 1.0) or not (0.0 <= cy <= 1.0):
                    bad(name, lineno, f"cx/cy 不在 [0,1]: cx={cx}, cy={cy}")
                    continue
                if not (0.0 < w <= 1.0) or not (0.0 < h <= 1.0):
                    bad(name, lineno, f"w/h 不在 (0,1]: w={w}, h={h}")
                    continue
                if not (0.0 <= conf <= 1.0):
                    bad(name, lineno, f"confidence 不在 [0,1]: {conf}")
                    continue

                if (
                    cx - w / 2.0 < -1e-6
                    or cx + w / 2.0 > 1 + 1e-6
                    or cy - h / 2.0 < -1e-6
                    or cy + h / 2.0 > 1 + 1e-6
                ):
                    corner_bad = True

                classes_used[cls_id] = classes_used.get(cls_id, 0) + 1
                conf_min = min(conf_min, conf)
                conf_max = max(conf_max, conf)

            if nonempty > MAX_BOXES:
                warn(
                    f"{name}: {nonempty} 行超过每图 {MAX_BOXES} 框上限"
                    f"（评测方会按 conf 截断，仅警告）"
                )
            if corner_bad:
                warn(f"{name}: 存在框越出图像边界（cx±w/2 或 cy±h/2 超出 [0,1]）")
            if nonempty == 0:
                n_empty += 1

        # 期望 stem 对比
        actual_stems = set(entries)
        if expected_stems is not None:
            expected_list = _normalize_expected(expected_stems)
            expected_set = set(expected_list)
            if len(expected_list) != len(expected_set):
                warn("expected_stems 自身存在重复项（按集合比较）")
            res["missing"] = sorted(expected_set - actual_stems)
            res["extra"].extend(sorted(actual_stems - expected_set))
            if res["missing"]:
                casefold_actual: dict[str, str] = {}
                for stem in sorted(actual_stems):
                    casefold_actual.setdefault(stem.casefold(), stem)
                for stem in res["missing"]:
                    other = casefold_actual.get(stem.casefold())
                    if other is not None:
                        warn(f"文件名大小写不一致: 期望 {stem!r}，实际 {other!r}")
        else:
            # 无法判断缺图，但已有条目本身仍可检查。
            pass

    res["n_entries"] = len(file_infos)
    res["extra"] = sorted(set(res["extra"]))
    res["missing"] = sorted(set(res["missing"]))
    res["n_empty"] = int(n_empty)
    res["classes_used"] = {k: int(classes_used[k]) for k in sorted(classes_used)}
    res["conf_min"] = float(conf_min) if conf_min != math.inf else 0.0
    res["conf_max"] = float(conf_max) if conf_max != -math.inf else 0.0

    if suppressed_bad[0]:
        warn(
            f"bad_lines 共 {len(bad_lines) + suppressed_bad[0]} 条，"
            f"仅记录前 50 条"
        )
    if res["n_entries"] == 0:
        warn("zip 内没有任何文件条目")

    res["ok"] = not (
        res["missing"]
        or res["extra"]
        or res["nested"]
        or res["bad_lines"]
        or read_error
        or duplicate
        or res["n_entries"] == 0
    )
    return res
