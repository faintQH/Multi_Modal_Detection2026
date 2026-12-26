"""Capture the seven-model validation recipe's Test1000 candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "p4_mixup"))

from cache_views import MODELS, SCALES, use_microbatches
from evaluate_mixup import save_view, settings
from mmd.predict import collect_predictions

MODELS = (*MODELS, "mixup_off")
TEST = Path("data/raw/Test1000").resolve()
CACHE = ROOT / "decoded"
VIEWS = ROOT / "views"
NEW_WEIGHT = ROOT.parent / "p4_mixup/mixup_off/weights/last.pt"


def test_paths():
    extensions = {".jpeg", ".jpg", ".png"}
    ordered = sorted(path for path in (TEST / "visible").iterdir() if path.is_file() and path.suffix.lower() in extensions)
    names = {path.name for path in ordered}
    if len(ordered) != 1000 or len({path.stem for path in ordered}) != len(ordered):
        raise RuntimeError("Expected 1,000 test images with unique stems")
    for modality in ("infrared", "depth"):
        paired = {path.name for path in (TEST / modality).iterdir() if path.is_file() and path.suffix.lower() in extensions}
        if names != paired:
            raise RuntimeError(f"Test filenames do not align in {modality}: missing={len(names-paired)}, extra={len(paired-names)}")
    return ordered


def test_image(photo):
    from ultralytics.data.multimodal import read_three_modal_image

    cache = CACHE / f"{photo.stem}.npy"
    image = np.load(cache, allow_pickle=False) if cache.is_file() else read_three_modal_image(photo)
    if image.ndim != 3 or image.shape[-1] != 7 or image.dtype != np.uint8:
        raise ValueError(f"Unexpected decoded test input: {photo.name}")
    return image


