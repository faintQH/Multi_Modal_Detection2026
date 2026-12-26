"""生成与官方目录布局一致的合成三模态数据集，用于端到端冒烟测试。

用法::

    set PYTHONPATH=D:\\workwork\\mmd2026\\src
    python -m mmd.synth --out data\\synth --n-train 40 --n-test 10 --img-size 512
    python -m mmd.synth --out data\\synth --noise label,modal

输出目录::

    data/synth/Train2000/{visible,infrared,depth,labels}/
    data/synth/Test1000/{visible,infrared,depth,labels}/
    data/synth/synth.yaml

说明：官方 Test1000 没有 labels；这里为了让冒烟测试能直接拿 Test1000 当 val 集，
额外写了一份合成标签，真实数据不受影响。
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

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
MODALITIES: tuple[str, ...] = ("visible", "infrared", "depth")
SPLIT_DIRS: dict[str, str] = {"train": "Train2000", "test": "Test1000"}


# ---------------------------------------------------------------------------
# 图片读写（Windows 非 ASCII 路径安全）
# ---------------------------------------------------------------------------


def imwrite_unicode(path: str | Path, image: np.ndarray) -> None:
    """用 ``cv2.imencode + tofile`` 写 PNG，避免 OpenCV 在 Windows 中文路径下失败。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError(f"无法编码图片：{target}")
    buffer.tofile(str(target))


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class Box:
    """以像素整数坐标描述的目标框，标签由它精确归一化得到。"""

    cls: int
    x0: int
    y0: int
    x1: int
    y1: int
    shape: str  # "rect" 或 "circle"

    def normalized(self, size: int) -> tuple[float, float, float, float]:
        """返回归一化 cx, cy, w, h。"""
        width = self.x1 - self.x0
        height = self.y1 - self.y0
        cx = (self.x0 + self.x1) / 2.0 / size
        cy = (self.y0 + self.y1) / 2.0 / size
        return cx, cy, width / size, height / size


@dataclass
class LabelBox:
    """归一化标签框（可能已被标签噪声改动）。"""

    cls: int
    cx: float
    cy: float
    w: float
    h: float

    def as_dict(self) -> dict[str, float]:
        return {
            "cls": self.cls,
            "cx": round(self.cx, 9),
            "cy": round(self.cy, 9),
            "w": round(self.w, 9),
            "h": round(self.h, 9),
        }

    def line(self) -> str:
        return f"{self.cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


class ClassBag:
    """洗牌袋式类别采样：先打乱 12 类依次取，保证整个数据集覆盖全部类别。"""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.queue: list[int] = []

    def next(self) -> int:
        if not self.queue:
            self.queue = list(range(NUM_CLASSES))
            self.rng.shuffle(self.queue)
        return int(self.queue.pop())


# ---------------------------------------------------------------------------
# 生成各个模态
# ---------------------------------------------------------------------------


def _sample_boxes(rng: np.random.Generator, size: int, bag: ClassBag, max_boxes: int = 8) -> list[Box]:
    """随机 0~8 个目标；圆形目标用正方形外接框，保证标签与绘制范围一致。"""
    count = int(rng.integers(0, max_boxes + 1))
    boxes: list[Box] = []
    min_side = max(8, int(size * 0.06))
    max_side = max(min_side + 1, int(size * 0.30))
    for _ in range(count):
        cls = bag.next()
        shape = "rect" if rng.random() < 0.5 else "circle"
        width = int(rng.integers(min_side, max_side + 1))
        height = width if shape == "circle" else int(rng.integers(min_side, max_side + 1))
        if width >= size - 4 or height >= size - 4:
            continue
        x0 = int(rng.integers(2, size - width - 2))
        y0 = int(rng.integers(2, size - height - 2))
        boxes.append(Box(cls=cls, x0=x0, y0=y0, x1=x0 + width, y1=y0 + height, shape=shape))
    return boxes


def _draw_shape(image: np.ndarray, box: Box, color: Any, thickness: int = -1) -> None:
    """按 Box 的像素范围绘制实心矩形或椭圆。"""
    if box.shape == "circle":
        center = ((box.x0 + box.x1) // 2, (box.y0 + box.y1) // 2)
        axes = (max(1, (box.x1 - box.x0) // 2), max(1, (box.y1 - box.y0) // 2))
        cv2.ellipse(image, center, axes, 0, 0, 360, color, thickness, cv2.LINE_AA)
    else:
        cv2.rectangle(image, (box.x0, box.y0), (box.x1 - 1, box.y1 - 1), color, thickness, cv2.LINE_AA)


def _make_visible(rng: np.random.Generator, size: int, boxes: Sequence[Box]) -> np.ndarray:
    """随机背景 + 彩色目标 + 高斯噪声。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = rng.integers(30, 115, size=3).astype(np.float32)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    ramp = (np.cos(angle) * xx + np.sin(angle) * yy) / max(1, size - 1)
    image = base[None, None, :] + ramp[..., None] * rng.uniform(-28.0, 28.0)
    low = rng.integers(0, 256, size=(6, 6, 3), dtype=np.uint8)
    low = cv2.resize(low, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    image = image * 0.68 + low * 0.32
    image += rng.normal(0.0, 5.0, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)

    for box in boxes:
        color = tuple(int(v) for v in rng.integers(35, 256, size=3))
        _draw_shape(image, box, color)
        # 目标内部叠加一点纹理，避免模型只学到纯色
        patch = image[box.y0 : box.y1, box.x0 : box.x1]
        if patch.size:
            noise = rng.normal(0.0, 6.0, patch.shape)
            image[box.y0 : box.y1, box.x0 : box.x1] = np.clip(patch + noise, 0, 255).astype(np.uint8)
    return image


def _make_infrared(rng: np.random.Generator, size: int, boxes: Sequence[Box]) -> np.ndarray:
    """暗背景 + 目标位置高温亮块 + 模糊噪声。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    image = 12.0 + (xx / max(1, size - 1)) * 8.0 + (yy / max(1, size - 1)) * 4.0
    image = image + rng.normal(0.0, 3.0, (size, size))
    sigma = max(2.0, size * 0.014)
    for box in boxes:
        mask = np.zeros((size, size), dtype=np.float32)
        if box.shape == "circle":
            center = ((box.x0 + box.x1) // 2, (box.y0 + box.y1) // 2)
            axes = (max(1, (box.x1 - box.x0) // 2), max(1, (box.y1 - box.y0) // 2))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(mask, (box.x0, box.y0), (box.x1 - 1, box.y1 - 1), 1.0, -1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(mask, (0, 0), sigma)
        intensity = float(rng.uniform(150.0, 255.0))
        image += glow * intensity * 0.95

    noise = rng.normal(0.0, 7.0, (size, size)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 1.6)
    gray = np.clip(image + noise, 0, 255).astype(np.uint8)
    # 热红外按官方习惯保存为 3 通道，便于 7 通道拼接
    return np.repeat(gray[..., None], 3, axis=2)


def _make_depth(rng: np.random.Generator, size: int, boxes: Sequence[Box]) -> np.ndarray:
    """水平渐变背景 + 目标位置深度跳变 + 随机空洞（0 值）。"""
    ramp = np.tile(np.linspace(15.0, 240.0, size, dtype=np.float32), (size, 1))
    ramp += np.linspace(0.0, 20.0, size, dtype=np.float32)[:, None]
    for box in boxes:
        delta = float(rng.choice(np.array([-95.0, -65.0, 65.0, 95.0, 120.0])))
        ramp[box.y0 : box.y1, box.x0 : box.x1] += delta

    # 结构性空洞：随机矩形/圆形置 0
    for _ in range(int(rng.integers(4, 10))):
        side = int(rng.integers(max(4, size // 40), max(8, size // 10)))
        x = int(rng.integers(0, max(1, size - side)))
        y = int(rng.integers(0, max(1, size - side)))
        if rng.random() < 0.5:
            cv2.rectangle(ramp, (x, y), (x + side, y + side), 0.0, -1)
        else:
            cv2.circle(ramp, (x, y), max(2, side // 2), 0.0, -1)
    # 随机零散空洞
    holes = rng.random((size, size)) < 0.0015
    ramp[holes] = 0.0
    return np.clip(ramp, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 噪声注入
# ---------------------------------------------------------------------------


def parse_noise(value: str) -> set[str]:
    """解析 --noise：none / label / modal / both / label,modal。"""
    tokens = {token.strip().lower() for token in value.split(",") if token.strip()}
    if not tokens or tokens == {"none"}:
        return set()
    if "both" in tokens:
        return {"label", "modal"}
    unknown = tokens - {"label", "modal"}
    if unknown:
        raise ValueError(f"未知的噪声类型：{sorted(unknown)}；可选 none/label/modal/both")
    return tokens


def _apply_modal_noise(
    rng: np.random.Generator,
    size: int,
    infrared: np.ndarray,
    depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """模拟配准误差、IR 失效与深度空洞。"""
    # 15% 概率整幅 IR 失效
    if rng.random() < 0.15:
        infrared = np.full_like(infrared, int(rng.integers(0, 5)))
    else:
        dx = int(rng.integers(1, 5))
        dy = int(rng.integers(1, 5))
        shifted = np.full_like(infrared, int(np.median(infrared) * 0.25))
        shifted[dy:, dx:] = infrared[: size - dy, : size - dx]
        infrared = shifted

    # 深度额外挖洞
    for _ in range(int(rng.integers(6, 16))):
        side = int(rng.integers(max(3, size // 60), max(6, size // 14)))
        x = int(rng.integers(0, max(1, size - side)))
        y = int(rng.integers(0, max(1, size - side)))
        depth[y : y + side, x : x + side] = 0
    return infrared, depth


def _apply_label_noise(
    rng: np.random.Generator,
    boxes: Sequence[Box],
    size: int,
) -> list[LabelBox]:
    """模拟漏标、错类与坐标抖动。"""
    labels: list[LabelBox] = []
    for box in boxes:
        cx, cy, w, h = box.normalized(size)
        roll = rng.random()
        if roll < 0.12:  # 丢框
            continue
        cls = box.cls
        if roll < 0.24:  # 错类
            cls = int((box.cls + int(rng.integers(1, NUM_CLASSES))) % NUM_CLASSES)
        else:  # 坐标抖动
            cx += float(rng.normal(0.0, 0.02))
            cy += float(rng.normal(0.0, 0.02))
            w *= float(np.exp(rng.normal(0.0, 0.08)))
            h *= float(np.exp(rng.normal(0.0, 0.08)))
        w = float(np.clip(w, 0.01, 1.0))
        h = float(np.clip(h, 0.01, 1.0))
        cx = float(np.clip(cx, w / 2.0, 1.0 - w / 2.0))
        cy = float(np.clip(cy, h / 2.0, 1.0 - h / 2.0))
        labels.append(LabelBox(cls=cls, cx=cx, cy=cy, w=w, h=h))
    return labels


# ---------------------------------------------------------------------------
# 数据集生成
# ---------------------------------------------------------------------------


def _write_label(path: Path, labels: Sequence[LabelBox]) -> None:
    text = "".join(f"{label.line()}\n" for label in labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_yaml(out_dir: Path) -> Path:
    """与 prepare 生成的 yaml 保持同样风格；train/val 使用绝对目录路径。"""
    root = out_dir.resolve().as_posix()
    names = ", ".join(f"{idx}: {name}" for idx, name in enumerate(CLASS_NAMES))
    lines = [
        "# 由 mmd.synth 自动生成：官方同构的合成分区，用于端到端冒烟测试",
        f"path: {root}",
        f"train: {root}/{SPLIT_DIRS['train']}/visible",
        f"val: {root}/{SPLIT_DIRS['test']}/visible",
        f"test: {root}/{SPLIT_DIRS['test']}/visible",
        "channels: 7",
        f"nc: {NUM_CLASSES}",
        f"names: {{{names}}}",
        "",
    ]
    path = out_dir / "synth.yaml"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def generate_dataset(
    out_dir: str | Path,
    n_train: int = 40,
    n_test: int = 10,
    img_size: int = 512,
    seed: int = 0,
    noise: str = "none",
) -> dict[str, Any]:
    """生成合成数据集并返回清单（包含每张图的原始框与写出的标签框）。"""
    if n_train < 0 or n_test < 0:
        raise ValueError("n_train / n_test 不能为负数")
    if n_train + n_test == 0:
        raise ValueError("n_train 与 n_test 不能同时为 0")
    if img_size < 32:
        raise ValueError("img_size 至少为 32")

    noise_types = parse_noise(noise)
    out_path = Path(out_dir)
    rng = np.random.default_rng(seed)
    bag = ClassBag(rng)
    manifest: dict[str, Any] = {
        "out_dir": out_path.resolve().as_posix(),
        "img_size": img_size,
        "seed": seed,
        "noise": sorted(noise_types),
        "counts": {},
        "samples": [],
        "classes": set(),
    }

    for split, count in (("train", n_train), ("test", n_test)):
        split_dir = out_path / SPLIT_DIRS[split]
        for modality in MODALITIES:
            (split_dir / modality).mkdir(parents=True, exist_ok=True)
        labels_dir = split_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        manifest["counts"][split] = count

        for index in range(1, count + 1):
            stem = f"{index:06d}"
            boxes = _sample_boxes(rng, img_size, bag)
            visible = _make_visible(rng, img_size, boxes)
            infrared = _make_infrared(rng, img_size, boxes)
            depth = _make_depth(rng, img_size, boxes)

            if "modal" in noise_types:
                infrared, depth = _apply_modal_noise(rng, img_size, infrared, depth)

            if "label" in noise_types:
                label_boxes = _apply_label_noise(rng, boxes, img_size)
            else:
                label_boxes = [LabelBox(cls=box.cls, **dict(zip(("cx", "cy", "w", "h"), box.normalized(img_size)))) for box in boxes]

            imwrite_unicode(split_dir / "visible" / f"{stem}.png", visible)
            imwrite_unicode(split_dir / "infrared" / f"{stem}.png", infrared)
            imwrite_unicode(split_dir / "depth" / f"{stem}.png", depth)
            _write_label(labels_dir / f"{stem}.txt", label_boxes)

            original = [LabelBox(cls=box.cls, **dict(zip(("cx", "cy", "w", "h"), box.normalized(img_size)))) for box in boxes]
            manifest["classes"].update(box.cls for box in boxes)
            manifest["samples"].append(
                {
                    "split": split,
                    "stem": stem,
                    "boxes": [box.as_dict() for box in original],
                    "label_boxes": [box.as_dict() for box in label_boxes],
                    "n_drawn": len(boxes),
                    "n_labeled": len(label_boxes),
                }
            )

    yaml_path = _write_yaml(out_path)
    manifest["yaml"] = yaml_path.resolve().as_posix()
    manifest["classes"] = sorted(manifest["classes"])
    return manifest


def _configure_stdout() -> None:
    """输出被重定向时统一 UTF-8，避免 Windows 控制台代码页把中文写成乱码。"""
    stream = sys.stdout
    if not getattr(stream, "isatty", lambda: False)():
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        description="mmd2026 合成三模态数据集：官方同构目录，用于端到端冒烟测试。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", default="data/synth", help="输出根目录")
    parser.add_argument("--n-train", type=int, default=40, help="Train2000 图片数")
    parser.add_argument("--n-test", type=int, default=10, help="Test1000 图片数")
    parser.add_argument("--img-size", type=int, default=512, help="图片边长（正方形）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument(
        "--noise",
        default="none",
        help="噪声类型：none / label / modal / both，或逗号组合 label,modal",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    manifest = generate_dataset(
        args.out,
        n_train=args.n_train,
        n_test=args.n_test,
        img_size=args.img_size,
        seed=args.seed,
        noise=args.noise,
    )
    elapsed = time.perf_counter() - started
    print("[mmd.synth] 合成完成")
    print(f"      输出目录 : {manifest['out_dir']}")
    print(f"      图片尺寸 : {manifest['img_size']} x {manifest['img_size']}")
    print(f"      Train2000: {manifest['counts']['train']} 张")
    print(f"      Test1000 : {manifest['counts']['test']} 张")
    print(f"      噪声     : {manifest['noise'] if manifest['noise'] else ['none']}")
    print(f"      类别覆盖 : {len(manifest['classes'])}/{NUM_CLASSES} {manifest['classes']}")
    print(f"      yaml     : {manifest['yaml']}")
    print(f"      用时     : {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
