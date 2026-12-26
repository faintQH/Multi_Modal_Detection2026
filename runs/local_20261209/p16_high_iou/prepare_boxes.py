"""Prepare native multimodal crops around real detector proposals."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

from capture_proposals import ROOT, SCALES, group_key, source_paths

sys.path.insert(0, str(ROOT.parent / "p10_model_ablation"))

from mmd.metrics import _box_iou, _clip_gt_boxes
from mmd.tiles import label_path_for, read_labels
from mmd.predict import xyxy_to_cxcywh_norm
from replay_subsets import fuse_subset

PATCH = 64
CONTEXT = 1.8
MAX_PROPOSALS = 160
MIN_REG_SIDE = 32
FIELDS = ("chips", "features", "boxes", "target", "iou", "fit")


def calibration_groups(paths):
    groups = {group_key(photo.stem) for photo in paths}
    return {group for group in groups if int.from_bytes(hashlib.blake2s(group.encode(), digest_size=4).digest(), "little") % 9 == 0}


def labels_for(photo):
    rows = _clip_gt_boxes(read_labels(label_path_for(photo)))
    return rows[(rows[:, 3:5] > 0).all(axis=1)]


def image_array(photo):
    cache = photo.with_suffix(".npy")
    if not cache.is_file():
        cache = ROOT/"decoded"/f"{photo.stem}.npy"
    if cache.is_file():
        array = np.load(cache, allow_pickle=False)
    else:
        from ultralytics.data.multimodal import read_three_modal_image

        array = read_three_modal_image(photo)
    assert array.ndim == 3 and array.shape[-1] == 7 and array.dtype == np.uint8
    return array


