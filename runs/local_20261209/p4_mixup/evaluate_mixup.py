"""Evaluate the two fixed MixUp checkpoints and replay their E6 ensemble slot."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

import replay_fusion
from cache_views import MODELS, SCALES, VAL, use_microbatches, use_verified_input_cache
from diagnose import summarize
from mmd.metrics import evaluate, load_ground_truth_dir, load_predictions_dir
from mmd.predict import collect_predictions, fuse_views
from mmd.submission import write_results

MODES = ("mixup_on", "mixup_off")
VIEW_ROOT = ROOT / "views"
REFERENCE = Path("runs/models/e6_m960.pt")


def settings(augment):
    return argparse.Namespace(
        conf=0.001, iou=0.7, max_det=300, augment=augment, device="0", batch=8, limit=0,
    )


def save_view(view, target):
    stems = sorted(view)
    counts = np.array([len(view[stem][1]) for stem in stems])
    shapes = np.asarray([view[stem][3] for stem in stems])
    boxes = np.concatenate([np.column_stack(view[stem][:3]).astype(np.float32) for stem in stems])
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, stems=stems, counts=counts, shapes=shapes, boxes=boxes)
    temporary.replace(target)


