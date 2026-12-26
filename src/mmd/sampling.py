"""本地验证集相关工具：抽取验证集标注、按类别稀有度重采样训练列表。

用法：
    # 1) 从 prepare 生成的 val.txt 里抽出对应标注，得到可评测的 val_labels 目录
    python -m mmd.sampling valgt --list data/work/val.txt --out data/work/val_labels

    # 2) 生成类别平衡的训练列表（对稀有类所在图片重复采样）
    python -m mmd.sampling balance --list data/work/train.txt --out data/work/train_bal.txt --target 400

说明：竞赛评测 mAP 是"对所有类别取平均"，稀有类的 AP 在均值里权重相同，因此把稀有类样本
多过几遍，通常比在数据层面做 copy-paste 更稳妥（尤其小数据）。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

NUM_CLASSES = 12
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


def read_list(path: str | Path) -> list[Path]:
    """读取 ultralytics 风格的图片路径列表（一行一个绝对路径）。"""
    items: list[Path] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(Path(line))
    return items


def labels_path_for(image: Path) -> Path:
    """由 visible 图片路径推出同源 labels 目录下的 txt 路径。"""
    parts = list(image.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "visible":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"图片路径里没有 'visible' 目录: {image}")


def read_label_classes(txt: Path) -> list[int]:
    """读取一个标注文件里出现的类别 id（空文件返回空列表）。"""
    if not txt.is_file():
        return []
    out: list[int] = []
    for line in txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(int(float(line.split()[0])))
    return out


def extract_val_gt(list_path: str | Path, out_dir: str | Path, copy: bool = True) -> dict:
    """把验证集列表里每张图的标注复制到 ``out_dir``，供 ``mmd.metrics`` 直接评测。"""
    images = read_list(list_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    written = 0
    for img in images:
        src = labels_path_for(img)
        dst = out / f"{img.stem}.txt"
        if src.is_file():
            if copy:
                shutil.copy2(src, dst)
            else:
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            written += 1
        else:
            dst.write_text("", encoding="utf-8")  # 无标注 = 负样本
            missing.append(img.stem)
    return {"images": len(images), "labels_written": written, "labels_missing": missing, "out": str(out)}


def class_stats(images: list[Path]) -> dict:
    """统计类别实例数、含该类图片数、每图实例数。"""
    inst = Counter()
    img_cnt = Counter()
    per_image = []
    empty = 0
    for img in images:
        txt = labels_path_for(img)
        cls = read_label_classes(txt)
        if not cls:
            empty += 1
        per_image.append(len(cls))
        for c in cls:
            inst[c] += 1
        for c in set(cls):
            img_cnt[c] += 1
    return {
        "images": len(images),
        "empty_images": empty,
        "instances_per_class": {CLASS_NAMES.get(k, str(k)): int(v) for k, v in sorted(inst.items())},
        "images_per_class": {CLASS_NAMES.get(k, str(k)): int(v) for k, v in sorted(img_cnt.items())},
        "instances_per_image": {
            "mean": float(np.mean(per_image)) if per_image else 0.0,
            "max": int(np.max(per_image)) if per_image else 0,
            "p50": float(np.percentile(per_image, 50)) if per_image else 0.0,
        },
    }


def build_balanced_list(
    list_path: str | Path,
    out_path: str | Path,
    target: int = 400,
    max_repeat: int = 6,
    seed: int = 0,
) -> dict:
    """按"稀有类所在图片重复采样"生成新的训练列表。

    对每个类别 c，若其图片数 n_c < target，则把含 c 的图片重复 ceil(target / n_c) 次
    （上限 ``max_repeat``）。多类稀有会叠加，最终总长度适度增长。

    Returns:
        dict: 统计信息（原始长度、最终长度、每类重复系数）。
    """
    rng = np.random.default_rng(seed)
    images = read_list(list_path)
    if not images:
        raise ValueError(f"空列表: {list_path}")

    cls_per_img: list[set[int]] = [set(read_label_classes(labels_path_for(p))) for p in images]
    img_cnt = Counter()
    for s in cls_per_img:
        for c in s:
            img_cnt[c] += 1

    factors = {}
    for c in range(NUM_CLASSES):
        n = img_cnt.get(c, 0)
        factors[c] = 0.0 if n == 0 else min(max_repeat, math.ceil(target / n))

    out_items: list[Path] = list(images)
    for i, img in enumerate(images):
        extra = 0
        for c in cls_per_img[i]:
            extra = max(extra, int(factors[c]) - 1)
        for _ in range(extra):
            out_items.append(img)
    rng.shuffle(out_items)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(p.as_posix() for p in out_items) + "\n", encoding="utf-8")
    return {
        "source": str(list_path),
        "out": str(out),
        "orig": len(images),
        "final": len(out_items),
        "target": target,
        "factors": {CLASS_NAMES[c]: v for c, v in factors.items()},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="本地验证集抽取 / 类别平衡采样")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("valgt", help="抽取验证集标注")
    pv.add_argument("--list", required=True)
    pv.add_argument("--out", required=True)

    pb = sub.add_parser("balance", help="生成类别平衡训练列表")
    pb.add_argument("--list", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--target", type=int, default=400, help="每个类别期望的图片数")
    pb.add_argument("--max-repeat", type=int, default=6)
    pb.add_argument("--seed", type=int, default=0)

    ps = sub.add_parser("stats", help="打印类别分布")
    ps.add_argument("--list", required=True)

    args = p.parse_args(argv)
    if args.cmd == "valgt":
        info = extract_val_gt(args.list, args.out)
        print(json.dumps(info, ensure_ascii=False, indent=2)[:1500])
        return 0
    if args.cmd == "balance":
        info = build_balanced_list(args.list, args.out, args.target, args.max_repeat, args.seed)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "stats":
        info = class_stats(read_list(args.list))
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
