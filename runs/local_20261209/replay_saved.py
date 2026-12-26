"""Run cheap coordinate-only and ranking ablations on saved validation predictions."""
import json
from pathlib import Path

import numpy as np

from diagnose import corners
from mmd.metrics import evaluate, load_ground_truth_dir, load_predictions_dir
from mmd.predict import _iou_matrix
from mmd.submission import write_results

ROOT = Path(__file__).resolve().parent
BASE = Path("runs/pred/val_6models/labels")
TILES = Path("runs/pred/e8_sahi_tiles/labels")


def decay_duplicates(pred):
    """Downweight near duplicates with higher-scoring, same-class neighbors."""
    result = pred.copy()
    ious = _iou_matrix(corners(pred), corners(pred))
    same = pred[:, 0, None] == pred[None, :, 0]
    older = np.tril(ious * same, k=-1)
    strength = np.maximum(older.max(axis=1, initial=0) - 0.55, 0.0)
    result[:, 5] *= 1.0 - strength
    return result


def refine_coordinates(base, tiles):
    """Test a small coordinate update from confidently overlapping tile boxes."""
    result = base.copy()
    if not len(tiles):
        return result
    eligible = (base[:, 3] * base[:, 4]) < 0.002
    overlaps = _iou_matrix(corners(base), corners(tiles))
    overlaps *= (base[:, 0, None] == tiles[None, :, 0]) & (tiles[:, 5] >= 0.2)
    choices = np.argmax(overlaps, axis=1)
    use = eligible & (overlaps[np.arange(len(base)), choices] >= 0.60)
    result[use, 1:5] = base[use, 1:5] * 0.8 + tiles[choices[use], 1:5] * 0.2
    return result


def append_local_candidate(base, tiles, score_factor):
    """Add only confident, spatially isolated proposals with calibrated scores."""
    selected = tiles[(tiles[:, 3] * tiles[:, 4] < 0.002) & (tiles[:, 5] >= 0.25)].copy()
    overlaps = _iou_matrix(corners(selected), corners(base))
    same = selected[:, 0, None] == base[None, :, 0]
    new = selected[(overlaps * same).max(axis=1, initial=0) < 0.15]
    new[:, 5] *= score_factor
    return np.concatenate((base, new))


def main():
    gts = load_ground_truth_dir("data/work/val_labels")
    base = load_predictions_dir(BASE)
    tiles = load_predictions_dir(TILES)
    variants = {
        "baseline": base,
        "base_score_decay": {stem: decay_duplicates(rows) for stem, rows in base.items()},
        "coords_only_from_e8": {stem: refine_coordinates(rows, tiles[stem]) for stem, rows in base.items()},
        "append_e8_score_half": {stem: append_local_candidate(rows, tiles[stem], 0.5) for stem, rows in base.items()},
        "append_e8_score_quarter": {stem: append_local_candidate(rows, tiles[stem], 0.25) for stem, rows in base.items()},
    }
    report = {}
    for name, preds in variants.items():
        if name != "baseline":
            label_dir = ROOT / "p1_saved" / name / "labels"
            write_results(preds, sorted(gts), label_dir)
            preds = load_predictions_dir(label_dir)
        metrics = evaluate(preds, gts)
        result = {key: float(metrics[key]) for key in ("mAP50_95", "mAP50", "mAP75")}
        result["per_class_ap50_95"] = metrics["per_class_ap50_95"].tolist()
        report[name] = result
        print(name, result, flush=True)
    (ROOT / "p1_saved_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
