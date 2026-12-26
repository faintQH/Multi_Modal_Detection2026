"""Compare native tile recall and fusion against the locked seven-model baseline."""
import csv
import ctypes
import json
from pathlib import Path
import sys
import time

import numpy as np

from train_tiles import CHECKPOINT, OVERLAP, ROOT, RUN, SIZE, WORK, image_array, source_paths
from area_metrics import SIZES, format_scores, paired, prepare, scores
from cache_views import use_microbatches, use_verified_input_cache
from capture_proposals import SPLIT
from diagnose import matches
from evaluate_mixup import save_view, settings
from mmd.metrics import _box_iou, _clip_gt_boxes, evaluate, load_ground_truth_dir, load_predictions_dir
from mmd.predict import _iou_matrix, collect_predictions, xyxy_to_cxcywh_norm
from mmd.sahi import class_wise_nms, tile_origins
from mmd.submission import CLASS_NAMES, write_results
from paired_validation import group_key
from replay_subsets import NAMES, SCALES, fuse_subset, load_archive, load_view, read_original_views, write_snapshot

WHOLE_SCALES = (800, 960, 1280)
EDGE = 6
TILE_NMS = .60
TILE_MIN_SUPPORT_CONF = .05
NOVEL_OVERLAP = .40


def tile_rows(model, photo, *, read_image=image_array):
    image = read_image(photo)
    h, w = image.shape[:2]
    if min(h, w) < SIZE:
        return np.empty((0, 7)), (h, w)
    origins = tile_origins(h, w, SIZE, OVERLAP)
    tiles = [np.ascontiguousarray(image[y:y + SIZE, x:x + SIZE]) for x, y in origins]
    outputs = model.predict(source=tiles, imgsz=SIZE, rect=False, conf=.001, iou=.70, max_det=160,
                            batch=2, device="0", augment=False, verbose=False, save=False)
    gathered = []
    for index, ((x, y), result) in enumerate(zip(origins, outputs)):
        b = result.boxes.xyxy.cpu().numpy().astype(float)
        valid = ((b[:, 0] >= EDGE) | (x == 0)) & ((b[:, 1] >= EDGE) | (y == 0))
        valid &= ((b[:, 2] <= SIZE - EDGE) | (x + SIZE == w)) & ((b[:, 3] <= SIZE - EDGE) | (y + SIZE == h))
        b = b[valid] + [x, y, x, y]
        confidence = result.boxes.conf.cpu().numpy()[valid]
        category = result.boxes.cls.cpu().numpy()[valid]
        gathered.append(np.column_stack((b, confidence, category, np.full(len(b), index))))
    raw = np.concatenate(gathered)
    boxes, confidence, category = class_wise_nms(raw[:, :4], raw[:, 4], raw[:, 5], TILE_NMS)
    agreement = (_iou_matrix(boxes, raw[:, :4]) >= .55) & (category[:, None] == raw[None, :, 5])
    agreement &= raw[None, :, 4] >= TILE_MIN_SUPPORT_CONF
    count = sum(agreement[:, raw[:, 6] == index].any(1) for index in range(len(origins)))
    return np.column_stack((boxes, confidence, category, count)), (h, w)


def save_tiles(target, model, photos, *, read_image=image_array):
    found = []
    started = time.monotonic()
    for number, photo in enumerate(photos, 1):
        found.append(tile_rows(model, photo, read_image=read_image))
        if number % 100 == 0 or number == len(photos):
            print(f"{target.stem} {number}/{len(photos)} in {time.monotonic()-started:.1f}s", flush=True)
    rows, shapes = zip(*found)
    pending = target.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez(stream, stems=[p.stem for p in photos], counts=list(map(len, rows)), shapes=shapes, boxes=np.concatenate(rows))
    pending.replace(target)


def fuse(raw, shape, view_count, limit=100):
    result = fuse_subset(raw, shape, view_count, limit=limit).astype(float)
    result[:, 1:] /= 1_000_000
    return result


