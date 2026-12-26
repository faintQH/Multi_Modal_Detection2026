"""原生尺度切片训练数据（SAHI 训练侧）。

问题：现有模型用 ``imgsz=960`` 训练时，1920×1080 原图先被压到 960×540（0.5×），
目标像素只有原生的一半；而 SAHI 推理的 960 瓦片是 1:1 原生分辨率，目标像素翻倍。
实测直接套 SAHI：单模型 mAP50-95 从 0.4335 掉到 0.3807（−0.053），
整图 1920 推理更差（0.3545，−0.079）——都是"训练/推理尺度不匹配"。

本模块把训练图切成 960×960 的原生尺度瓦片（不缩放），让瓦片视图回到训练分布内：
    1920×1080 图 → 2 个 960×960 原生裁剪（贪心覆盖尽可能多的 GT 中心）
    640×360 图   → 1 个 960×960 画布（等比放大到 960×540 后居中填充，等价于推理端的 letterbox）

输出布局与 ultralytics 的 ``visible → labels`` 约定一致，可直接作为普通数据集训练：
    out/visible/<stem>__t00.png
    out/infrared/<stem>__t00.png
    out/depth/<stem>__t00.png
    out/labels/<stem>__t00.txt        # class cx cy w h（相对瓦片归一化）
    out/train_tiles.txt               # 按原始平衡列表的重复次数展开每个瓦片
    out/report.json

用法：
    python -m mmd.tiles --list data/work/train_bal.txt \
        --out data/work/tiles_960 --size 960 --per-image 2 \
        --data-yaml data/work/mmd2026_tiles.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NUM_CLASSES = 12
PAD_VALUE = 114  # 与 ultralytics LetterBox 的 padding_value 一致
MIN_BOX_PX = 2.0  # 缩放后短边小于该值的框丢掉


# ----------------------------------------------------------------------------------
# 路径 / 标签
# ----------------------------------------------------------------------------------
def label_path_for(image_path: Path) -> Path:
    """把 ``.../visible/xxx.png`` 映射到 ``.../labels/xxx.txt``（ultralytics 约定）。"""
    sa = f"{os.sep}visible{os.sep}"
    sb = f"{os.sep}labels{os.sep}"
    text = str(image_path)
    if sa not in text:
        raise ValueError(f"图片路径里没有 visible 目录，无法定位标签: {text}")
    return Path(sb.join(text.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt")


def read_labels(path: Path) -> np.ndarray:
    """读 YOLO txt（归一化 cx cy w h）→ (N,5) float64；裁剪到 [0,1] 并丢掉退化框。"""
    if not path.is_file():
        return np.zeros((0, 5), dtype=np.float64)
    rows: list[list[float]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            vals = [float(x) for x in parts[:5]]
        except ValueError:
            continue
        cls = vals[0]
        if not (0 <= cls < NUM_CLASSES):
            continue
        rows.append(vals)
    if not rows:
        return np.zeros((0, 5), dtype=np.float64)
    arr = np.asarray(rows, dtype=np.float64)
    arr[:, 1:] = np.clip(arr[:, 1:], 0.0, 1.0)
    wh = arr[:, 3:5]
    arr = arr[(wh[:, 0] > 1e-6) & (wh[:, 1] > 1e-6)]
    return arr


def labels_to_pixels(labels: np.ndarray, w: int, h: int) -> np.ndarray:
    """(N,5) 归一化 cxcywh → (N,4) 像素 xyxy。"""
    out = np.zeros((len(labels), 4), dtype=np.float64)
    if not len(labels):
        return out
    cx, cy, bw, bh = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]
    out[:, 0] = (cx - bw / 2) * w
    out[:, 1] = (cy - bh / 2) * h
    out[:, 2] = (cx + bw / 2) * w
    out[:, 3] = (cy + bh / 2) * h
    return out


# ----------------------------------------------------------------------------------
# 裁剪规划
# ----------------------------------------------------------------------------------
def _inside_mask(centers: np.ndarray, x0: float, y0: float, size: int) -> np.ndarray:
    if not len(centers):
        return np.zeros((0,), dtype=bool)
    return (
        (centers[:, 0] >= x0)
        & (centers[:, 0] < x0 + size)
        & (centers[:, 1] >= y0)
        & (centers[:, 1] < y0 + size)
    )


def plan_crops(
    h: int,
    w: int,
    size: int,
    boxes_px: np.ndarray,
    per_image: int,
    rng: np.random.Generator,
    max_extra: int = 2,
) -> tuple[list[tuple[int, int]], float]:
    """为一张大图选 ``per_image`` 个原生裁剪（贪心覆盖 GT 中心），必要时补 1~2 个。

    返回 ``(origins, covered_fraction)``。covered_fraction 按框数统计，
    即"中心至少落在一个裁剪里"的框占比。
    """
    max_x, max_y = max(w - size, 0), max(h - size, 0)
    centers = np.stack(
        [(boxes_px[:, 0] + boxes_px[:, 2]) / 2, (boxes_px[:, 1] + boxes_px[:, 3]) / 2], axis=1
    ) if len(boxes_px) else np.zeros((0, 2), dtype=np.float64)

    # 候选位置：随机 + 四角/边缘，保证有足够的多样性
    n_cand = 64
    cand = [(int(rng.integers(0, max_x + 1)), int(rng.integers(0, max_y + 1))) for _ in range(n_cand)]
    cand += [(0, 0), (max_x, 0), (0, max_y), (max_x, max_y)]
    # 去重且保持稳定
    seen: set[tuple[int, int]] = set()
    candidates = [c for c in cand if not (c in seen or seen.add(c))]

    covered = np.zeros((len(centers),), dtype=bool)
    origins: list[tuple[int, int]] = []
    for _ in range(per_image):
        best, best_gain = None, -1
        for x0, y0 in candidates:
            gain = int((_inside_mask(centers, x0, y0, size) & ~covered).sum())
            if gain > best_gain:
                best, best_gain = (x0, y0), gain
        if best is None:
            break
        if best_gain <= 0 and origins:
            # 已无新框可覆盖：选一个离已有裁剪最远的位置，保证第二片看到的是不同区域
            best = max(
                candidates,
                key=lambda c: min(abs(c[0] - o[0]) + abs(c[1] - o[1]) for o in origins),
            )
        origins.append(best)
        covered |= _inside_mask(centers, best[0], best[1], size)

    # 覆盖兜底：还有框中心没被覆盖时，以该框为中心补裁剪（最多 max_extra 个）
    extra = 0
    while extra < max_extra and len(centers) and not covered.all():
        idx = int(np.argmax(np.where(covered, -1.0, boxes_px[:, 2] - boxes_px[:, 0]) *
                            np.where(covered, 0.0, boxes_px[:, 3] - boxes_px[:, 1])))
        cx, cy = centers[idx]
        x0 = int(np.clip(np.round(cx - size / 2), 0, max_x))
        y0 = int(np.clip(np.round(cy - size / 2), 0, max_y))
        if (x0, y0) in origins:
            # 该位置已选过仍没覆盖到（框中心在边界），换一个偏移
            for dx, dy in ((size // 4, 0), (-size // 4, 0), (0, size // 4), (0, -size // 4)):
                cand_pos = (int(np.clip(x0 + dx, 0, max_x)), int(np.clip(y0 + dy, 0, max_y)))
                if cand_pos not in origins:
                    x0, y0 = cand_pos
                    break
        origins.append((x0, y0))
        covered |= _inside_mask(centers, x0, y0, size)
        extra += 1

    frac = float(covered.mean()) if len(centers) else 1.0
    # 去掉完全重复的位置，保持顺序
    uniq: list[tuple[int, int]] = []
    for o in origins:
        if o not in uniq:
            uniq.append(o)
    return uniq, frac


def transform_labels(
    labels: np.ndarray,
    src_w: int,
    src_h: int,
    size: int,
    scale: float,
    ox: float,
    oy: float,
) -> np.ndarray:
    """把原图标签变换到瓦片坐标系（scale + offset），裁剪、丢弃、再归一化。

    ``ox/oy`` 是原图 (0,0) 在瓦片中的位置（裁剪时为 −x0/−y0，缩放填充时为填充偏移）。
    只保留中心落在瓦片内的框（与 SAHI 瓦片训练/推理的常规做法一致）。
    """
    if not len(labels):
        return np.zeros((0, 5), dtype=np.float64)
    px = labels_to_pixels(labels, src_w, src_h) * scale
    px[:, [0, 2]] += ox
    px[:, [1, 3]] += oy

    cx = (px[:, 0] + px[:, 2]) / 2
    cy = (px[:, 1] + px[:, 3]) / 2
    keep = (cx >= 0) & (cx <= size) & (cy >= 0) & (cy <= size)
    px, labels = px[keep], labels[keep]
    if not len(px):
        return np.zeros((0, 5), dtype=np.float64)

    px[:, [0, 2]] = np.clip(px[:, [0, 2]], 0, size)
    px[:, [1, 3]] = np.clip(px[:, [1, 3]], 0, size)
    bw = px[:, 2] - px[:, 0]
    bh = px[:, 3] - px[:, 1]
    valid = (bw >= MIN_BOX_PX) & (bh >= MIN_BOX_PX)
    px, labels, bw, bh = px[valid], labels[valid], bw[valid], bh[valid]
    if not len(px):
        return np.zeros((0, 5), dtype=np.float64)

    out = np.zeros((len(px), 5), dtype=np.float64)
    out[:, 0] = labels[:, 0]
    out[:, 1] = (px[:, 0] + bw / 2) / size
    out[:, 2] = (px[:, 1] + bh / 2) / size
    out[:, 3] = bw / size
    out[:, 4] = bh / size
    return out


# ----------------------------------------------------------------------------------
# 单图处理
# ----------------------------------------------------------------------------------
def _read_7ch(path: Path) -> np.ndarray:
    from ultralytics.data.multimodal import read_three_modal_image

    return read_three_modal_image(str(path))


def _write_tile(
    arr: np.ndarray,
    size: int,
    out_visible: Path,
    out_infrared: Path,
    out_depth: Path,
    stem: str,
    labels: np.ndarray,
    x0: int = 0,
    y0: int = 0,
    scale: float = 1.0,
    resize_to: tuple[int, int] | None = None,
    offset: tuple[int, int] = (0, 0),
) -> int:
    """写出一个瓦片的三个模态与标签，返回写入的框数。"""
    if resize_to is not None:
        h2, w2 = resize_to
        resized = np.empty((h2, w2, arr.shape[2]), dtype=arr.dtype)
        for c in range(arr.shape[2]):
            resized[..., c] = cv2_resize(arr[..., c], w2, h2)
        canvas = np.full((size, size, arr.shape[2]), PAD_VALUE, dtype=np.uint8)
        ox, oy = offset
        canvas[oy : oy + h2, ox : ox + w2] = resized
        tile = canvas
    else:
        tile = np.ascontiguousarray(arr[y0 : y0 + size, x0 : x0 + size])

    if tile.shape[0] != size or tile.shape[1] != size:
        raise ValueError(f"瓦片尺寸异常: {tile.shape} (期望 {size}×{size})")

    import cv2

    cv2.imwrite(str(out_visible / f"{stem}.png"), np.ascontiguousarray(tile[..., :3]))
    cv2.imwrite(str(out_infrared / f"{stem}.png"), np.ascontiguousarray(tile[..., 3:6]))
    cv2.imwrite(str(out_depth / f"{stem}.png"), np.ascontiguousarray(tile[..., 6]))

    lines = [
        f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}"
        for r in labels
        if r[3] > 0 and r[4] > 0
    ]
    (out_visible.parent / "labels" / f"{stem}.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
    return len(lines)


def cv2_resize(channel: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    return cv2.resize(channel, (w, h), interpolation=cv2.INTER_LINEAR)


def process_image(
    path: Path,
    out_root: Path,
    size: int,
    per_image: int,
    seed: int,
) -> dict:
    """处理一张原图 → 写 1~N 个瓦片，返回统计信息。"""
    arr = _read_7ch(path)
    h, w = arr.shape[:2]
    labels = read_labels(label_path_for(path))
    boxes_px = labels_to_pixels(labels, w, h)
    rng = np.random.default_rng(seed)

    out_visible = out_root / "visible"
    out_infrared = out_root / "infrared"
    out_depth = out_root / "depth"
    (out_root / "labels").mkdir(parents=True, exist_ok=True)

    tiles: list[str] = []
    kept_boxes = 0
    covered = 1.0

    if h <= size and w <= size:
        # 小图（640×360）：等比放大填满后居中填充，等价于推理端 letterbox
        scale = min(size / w, size / h)
        w2, h2 = min(size, int(round(w * scale))), min(size, int(round(h * scale)))
        ox, oy = (size - w2) // 2, (size - h2) // 2
        stem = f"{path.stem}__t00"
        new_labels = transform_labels(labels, w, h, size, scale, ox, oy)
        kept_boxes += _write_tile(
            arr,
            size,
            out_visible,
            out_infrared,
            out_depth,
            stem,
            new_labels,
            resize_to=(h2, w2),
            offset=(ox, oy),
        )
        tiles.append(stem)
    else:
        origins, covered = plan_crops(h, w, size, boxes_px, per_image, rng)
        for k, (x0, y0) in enumerate(origins):
            stem = f"{path.stem}__t{k:02d}"
            new_labels = transform_labels(labels, w, h, size, 1.0, -x0, -y0)
            kept_boxes += _write_tile(
                arr, size, out_visible, out_infrared, out_depth, stem, new_labels, x0=x0, y0=y0
            )
            tiles.append(stem)

    return {
        "image": str(path),
        "h": h,
        "w": w,
        "gt_boxes": int(len(labels)),
        "kept_boxes": int(kept_boxes),
        "center_coverage": round(float(covered), 4),
        "tiles": tiles,
    }


# ----------------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------------
def build_yaml(base_yaml: Path, train_list: Path, out_yaml: Path) -> dict:
    import yaml as _yaml

    cfg = _yaml.safe_load(base_yaml.read_text(encoding="utf-8")) or {}
    cfg.pop("mmd", None)  # 训练时由 mmd.train.ensure_mmd_aug 重新写入
    cfg["train"] = str(train_list)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(_yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return cfg


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="生成原生尺度 SAHI 训练瓦片")
    p.add_argument("--list", default="data/work/train_bal.txt", help="平衡后的训练图片列表")
    p.add_argument("--out", default="data/work/tiles_960", help="瓦片输出目录")
    p.add_argument("--size", type=int, default=960, help="瓦片边长（同时是训练 imgsz）")
    p.add_argument("--per-image", type=int, default=2, help="每张大图的原生裁剪数")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试）")
    p.add_argument("--overwrite", action="store_true", help="清空已有输出目录")
    p.add_argument("--base-yaml", default="data/work/mmd2026.yaml")
    p.add_argument("--data-yaml", default="data/work/mmd2026_tiles.yaml")
    p.add_argument("--list-out", default="", help="瓦片训练列表输出（默认 <out>/train_tiles.txt）")
    args = p.parse_args(argv)

    list_path = (ROOT / args.list) if not Path(args.list).is_absolute() else Path(args.list)
    out_root = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    if not list_path.is_file():
        print(f"[tiles] 找不到训练列表: {list_path}")
        return 2

    entries = [Path(x.strip()) for x in list_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    entries = [e if e.is_absolute() else ROOT / e for e in entries]
    uniq: list[Path] = []
    occurrences: dict[str, int] = {}
    for e in entries:
        key = str(e)
        occurrences[key] = occurrences.get(key, 0) + 1
        if occurrences[key] == 1:
            uniq.append(e)

    if args.overwrite and out_root.exists():
        import shutil

        shutil.rmtree(out_root)
    for sub in ("visible", "infrared", "depth", "labels"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    if args.limit:
        uniq = uniq[: args.limit]

    print(f"[tiles] {len(entries)} 条训练记录 / {len(uniq)} 张唯一图；"
          f"瓦片 {args.size}px，每张大图 {args.per_image} 片", flush=True)
    t0 = time.time()
    results: list[dict] = []
    errors: list[str] = []

    def job(i: int) -> dict | None:
        path = uniq[i]
        try:
            return process_image(path, out_root, args.size, args.per_image, seed=args.seed * 100003 + i)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}: {exc!r}")
            return None

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for k, res in enumerate(pool.map(job, range(len(uniq))), 1):
            if res is not None:
                results.append(res)
            if k % 100 == 0 or k == len(uniq):
                print(f"[tiles] {k}/{len(uniq)} 张，累计瓦片 {sum(len(r['tiles']) for r in results)}，"
                      f"{time.time() - t0:.1f}s", flush=True)

    tile_map = {r["image"]: r["tiles"] for r in results}
    lines: list[str] = []
    for e in entries:
        for stem in tile_map.get(str(e), []):
            lines.append(str(out_root / "visible" / f"{stem}.png"))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(lines))
    lines = [lines[i] for i in order]

    list_out = Path(args.list_out) if args.list_out else out_root / "train_tiles.txt"
    list_out = list_out if list_out.is_absolute() else ROOT / list_out
    list_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    covered = [r["center_coverage"] for r in results if r["gt_boxes"]]
    report = {
        "unique_images": len(uniq),
        "processed_images": len(results),
        "errors": errors,
        "tile_size": args.size,
        "per_image": args.per_image,
        "tiles": sum(len(r["tiles"]) for r in results),
        "train_list_entries": len(lines),
        "gt_boxes_seen": sum(r["gt_boxes"] for r in results),
        "kept_boxes": sum(r["kept_boxes"] for r in results),
        "center_coverage_mean": round(float(np.mean(covered)), 4) if covered else None,
        "center_coverage_p10": round(float(np.percentile(covered, 10)), 4) if covered else None,
        "images_full_coverage": int(sum(1 for c in covered if c >= 0.999)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    base_yaml = (ROOT / args.base_yaml) if not Path(args.base_yaml).is_absolute() else Path(args.base_yaml)
    data_yaml = (ROOT / args.data_yaml) if not Path(args.data_yaml).is_absolute() else Path(args.data_yaml)
    if base_yaml.is_file():
        build_yaml(base_yaml, list_out, data_yaml)
        print(f"[tiles] 数据 yaml: {data_yaml}")
    else:
        print(f"[tiles] 跳过数据 yaml（找不到 {base_yaml}）")

    print("[tiles] 完成: " + json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
