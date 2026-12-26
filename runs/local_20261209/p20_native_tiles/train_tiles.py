"""Fine-tune E6 on native-resolution crops of the locked fitting images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
sys.path[:0] = [str(WORK / "p16_high_iou"), str(WORK / "p10_model_ablation")]

from capture_proposals import CHECKPOINT, source_paths
from mmd.metrics import _clip_gt_boxes
from mmd.sahi import tile_origins
from mmd.tiles import _write_tile, label_path_for, labels_to_pixels, read_labels
from prepare_boxes import ROOT as DECODED_ROOT, calibration_groups, image_array
from paired_validation import group_key

SIZE = 768
OVERLAP = .25
SEED = 200768
EPOCHS = 8
RUN = ROOT / "e6_native768"
RARE_CLASSES = (1, 5, 7, 10, 11)


def stable_number(stem):
    data = f"{SEED}/{stem}".encode()
    return int.from_bytes(hashlib.blake2s(data, digest_size=4).digest(), "little")


def visible_fraction(boxes, origin):
    local = boxes - np.tile(origin, 2)
    clipped = local.clip(0, SIZE)
    dims = (clipped[:, 2:] - clipped[:, :2]).clip(0)
    fraction = dims.prod(1) / (boxes[:, 2:] - boxes[:, :2]).prod(1).clip(1e-9)
    return clipped, dims, fraction


def choose_origins(boxes, classes, shape, rng):
    h, w = shape
    grid = tile_origins(h, w, SIZE, OVERLAP)
    if not len(boxes):
        return [grid[rng.integers(len(grid))]]
    rare = np.isin(classes, RARE_CLASSES)
    small = np.sqrt((boxes[:, 2:] - boxes[:, :2]).prod(1)) < 64
    origins = list(grid)
    for _ in range(6):
        index = rng.integers(len(boxes))
        center = (boxes[index, :2] + boxes[index, 2:]) / 2
        proposed = np.rint(center - SIZE * rng.uniform(.30, .70, size=2)).astype(int)
        origins.append(tuple(proposed.clip([0, 0], [w - SIZE, h - SIZE])))
    origins = list(dict.fromkeys(origins))
    cover = np.asarray([visible_fraction(boxes, pos)[2] for pos in origins])
    weight = 1 + small + 2 * rare
    ranking = ((cover >= .92) * weight).sum(1) + .1 * cover.sum(1) + rng.uniform(0, .5, len(cover))
    index = int(ranking.argmax())
    selected = [origins[index]]
    missing_rare = rare & (cover[index] < .85)
    if missing_rare.any():
        extra = ((cover >= .9) * missing_rare).sum(1)
        winner = int(extra.argmax())
        if extra[winner] > 0:
            selected.append(origins[winner])
    return selected


def write_manifest(path, rows):
    temporary = path.with_suffix(".pending")
    temporary.write_text("".join(p.as_posix() + "\n" for p in rows), encoding="utf-8")
    temporary.replace(path)


def prepare():
    from ultralytics.data.multimodal import read_three_modal_image

    paths = source_paths()
    output = ROOT / "train_tiles"
    channels = [output / name for name in ("visible", "infrared", "depth", "labels")]
    for path in channels:
        path.mkdir(parents=True, exist_ok=True)
    design = ROOT / "design.json"
    if design.is_file():
        records = json.loads(design.read_text(encoding="utf-8"))
        if {row["source"] for row in records["sources"]} != {p.name for p in paths["train"]}:
            raise ValueError("Stored tile training plan differs from the locked fitting split")
        return

    def generate(photo):
        image = image_array(photo)
        h, w = image.shape[:2]
        keep_whole = min(h, w) < SIZE or stable_number(photo.stem) % 5 == 0
        labels = _clip_gt_boxes(read_labels(label_path_for(photo)))
        labels = labels[(labels[:, 3:5] > 0).all(1)]
        boxes = labels_to_pixels(labels, w, h)
        crops = []
        used = np.zeros(len(labels), dtype=bool)
        if min(h, w) >= SIZE:
            rng = np.random.default_rng(stable_number(photo.stem))
            for index, (x, y) in enumerate(choose_origins(boxes, labels[:, 0], (h, w), rng)):
                clipped, dims, fraction = visible_fraction(boxes, (x, y))
                keep = (dims >= 2).all(1) & (fraction >= .20)
                transformed = np.column_stack((labels[keep, 0], (clipped[keep, :2] + dims[keep] / 2) / SIZE, dims[keep] / SIZE))
                stem = f"{photo.stem}__native768_{index}"
                visible = channels[0] / f"{stem}.png"
                _write_tile(image, SIZE, *channels[:3], stem, transformed, x0=int(x), y0=int(y))
                if stable_number(photo.stem) % 79 == 0:
                    np.testing.assert_array_equal(read_three_modal_image(visible), image[y:y + SIZE, x:x + SIZE])
                crops.append({"image": visible.as_posix(), "origin_xy": [int(x), int(y)], "boxes": len(transformed)})
                used |= fraction >= .92
        return {"source": photo.name, "source_shape": [h, w], "whole": keep_whole, "tiles": crops,
                "source_boxes": len(labels), "nearly_complete_tile_boxes": int(used.sum())}

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = []
        for number, row in enumerate(pool.map(generate, paths["train"]), 1):
            sources.append(row)
            if number % 200 == 0 or number == len(paths["train"]):
                print(f"Prepared {number}/{len(paths['train'])} official fitting images in {time.monotonic()-start:.1f}s", flush=True)
    originals = {photo.name: photo for photo in paths["train"]}
    full = [originals[row["source"]] for row in sources if row["whole"]]
    tiles = [Path(tile["image"]) for row in sources for tile in row["tiles"]]
    if any(not img.is_file() for img in tiles) or any(not row["tiles"] and not row["whole"] for row in sources):
        raise ValueError("The training list does not cover the source split")
    tune = calibration_groups(paths["train"])
    monitor = [photo for photo in paths["train"] if group_key(photo.stem) in tune]
    write_manifest(ROOT / "train.txt", full + tiles)
    write_manifest(ROOT / "monitor.txt", monitor)
    config = yaml.safe_load(Path("data/work/mmd2026.yaml").read_text(encoding="utf-8"))
    config.pop("test", None)
    config.update(train=(ROOT / "train.txt").as_posix(), val=(ROOT / "monitor.txt").as_posix())
    (ROOT / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    summary = {"split": {part: len(photos) for part, photos in paths.items()}, "native_pixels": SIZE, "overlap": OVERLAP,
               "training_tiles": len(tiles), "training_whole_images": len(full), "training_monitor_images": len(monitor),
               "prepared_seconds": time.monotonic()-start, "sources": sources}
    pending = design.with_suffix(".pending")
    pending.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pending.replace(design)
    print(f"{len(tiles)} native tiles plus {len(full)} whole images, fixed validation of 333 originals", flush=True)


def train(batch, epochs):
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer

    class TileTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            dataset.npy_files = [path if path.is_file() else DECODED_ROOT / "decoded" / path.name for path in dataset.npy_files]
            return dataset

    torch.set_num_threads(3)
    last = RUN / "weights/last.pt"
    history = RUN / "results.csv"
    if last.exists() and history.exists():
        with history.open(encoding="utf-8", newline="") as stream:
            if len(list(csv.DictReader(stream))) >= epochs:
                return
    arguments = {"model": str(CHECKPOINT.resolve()), "data": str(ROOT / "data.yaml"), "epochs": epochs,
                 "imgsz": SIZE, "device": "0", "batch": batch, "workers": 2, "project": str(ROOT), "name": RUN.name,
                 "exist_ok": True, "cache": False, "amp": True, "plots": False, "val": False, "freeze": 8,
                 "optimizer": "AdamW", "lr0": .00025, "lrf": .20, "cos_lr": True, "warmup_epochs": .5, "nbs": 12,
                 "mosaic": 0., "mixup": 0., "scale": .10, "translate": .06, "close_mosaic": 0, "seed": SEED}
    if last.exists():
        arguments["resume"] = str(last)
    TileTrainer(overrides=arguments).train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    state = ctypes.windll.kernel32.SetThreadExecutionState if sys.platform == "win32" else None
    if state:
        state(0x80000001)
    try:
        prepare() if args.stage == "prepare" else train(args.batch, args.epochs)
    finally:
        if state:
            state(0x80000000)
