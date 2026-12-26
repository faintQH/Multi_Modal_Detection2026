"""Capture identical detector candidates on the official grouped train and holdout images."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SPLIT = ROOT.parent / "p11_box_quality" / "strict_prefix_split"
CHECKPOINT = Path("runs/models/e6_m960.pt")
SCALES = (960, 1920)
SHARD = 160
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent / "p4_mixup")]

from evaluate_mixup import save_view, settings
from mmd.predict import collect_predictions
from paired_validation import group_key
from replay_fusion import load_view


def source_paths():
    base = Path("data/raw/Train2000/visible").resolve()
    paths = {part: sorted(Path(line).resolve() for line in (SPLIT/f"{part}.txt").read_text(encoding="utf-8").splitlines() if line)
             for part in ("train", "val")}
    if {part: len(rows) for part, rows in paths.items()} != {"train": 1667, "val": 333}:
        raise ValueError("The locked split must contain 1667 training and 333 holdout images")
    if any(path.parent != base for rows in paths.values() for path in rows):
        raise ValueError("All image paths must refer to official labeled Train2000 inputs")
    groups = {part: {group_key(path.stem) for path in rows} for part, rows in paths.items()}
    if groups["train"] & groups["val"] or len({p.stem for rows in paths.values() for p in rows}) != 2000:
        raise ValueError("The training and holdout partitions share a filename group or stem")
    return paths


