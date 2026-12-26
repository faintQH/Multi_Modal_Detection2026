"""Compare class-aware recall by object size and test a box-localization oracle."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from mmd.metrics import evaluate, load_ground_truth_dir, load_predictions_dir
from mmd.predict import _iou_matrix

ROOT = Path(__file__).resolve().parent
BUCKETS = (0.0005, 0.002, 0.008)
IOUS = (0.50, 0.75, 0.90)
RUNS = ("val_6models", "val_e6", "e6_sahi_g960", "e8_sahi_g960", "route_d0.1_c0.3_iou0.6")


def corners(rows):
    return np.clip(
        np.column_stack((rows[:, 1:3] - rows[:, 3:5] / 2, rows[:, 1:3] + rows[:, 3:5] / 2)),
        0, 1,
    )


def matches(pred, gt, same_ious, threshold):
    """Find one GT per prediction in score order using the evaluator match rule."""
    chosen = np.full(len(pred), -1, dtype=int)
    remaining = np.ones(len(gt), dtype=bool)
    for index in np.argsort(-pred[:, 5], kind="stable"):
        if not remaining.any():
            break
        overlaps = np.where(remaining, same_ious[index], -1)
        best = int(overlaps.argmax())
        if overlaps[best] >= threshold:
            chosen[index] = best
            remaining[best] = False
    return chosen


def summarize(preds, gts, extensions):
    counts = defaultdict(lambda: np.zeros(4, dtype=int))
    errors = Counter()
    oracle = {}
    for stem, gt in gts.items():
        pred = preds.get(stem, np.empty((0, 6)))
        boxes = corners(gt)
        area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        overlaps = _iou_matrix(corners(pred), boxes)
        is_same = pred[:, 0, None] == gt[None, :, 0]
        same = np.where(is_same, overlaps, -1)
        resolved = np.zeros((len(gt), len(IOUS)), dtype=bool)
        for bucket, threshold in enumerate(IOUS):
            chosen = matches(pred, gt, same, threshold)
            resolved[chosen[chosen >= 0], bucket] = True
        # Best overlaps per object are reported separately from one-to-one recall.
        best_same = same.max(axis=1, initial=-1)
        best_other = np.where(is_same, -1, overlaps).max(axis=1, initial=-1)
        selected = matches(pred, gt, same, 0.5)
        for index, match in enumerate(selected):
            if match >= 0:
                errors["matched_50"] += 1
            elif best_same[index] >= 0.5:
                errors["duplicate_50"] += 1
            elif best_other[index] >= 0.5:
                errors["wrong_class_near_gt_50"] += 1
            elif best_same[index] >= 0.1:
                errors["mislocalized_same_class"] += 1
            else:
                errors["other_unmatched"] += 1
        revised = pred.copy()
        valid = selected >= 0
        matched_boxes = boxes[selected[valid]]
        revised[valid, 1:3] = (matched_boxes[:, :2] + matched_boxes[:, 2:]) / 2
        revised[valid, 3:5] = matched_boxes[:, 2:] - matched_boxes[:, :2]
        oracle[stem] = revised
        for index, size in enumerate(np.digitize(area, BUCKETS)):
            row = np.r_[1, resolved[index]]
            counts["total"] += row
            counts[f"area_{size}"] += row
            counts[f"{extensions[stem]}_area_{size}"] += row
            counts[f"class_{int(gt[index, 0])}"] += row

    score = evaluate(preds, gts)
    ceiling = evaluate(oracle, gts)
    metrics = ("mAP50_95", "mAP50", "mAP75")

    return {
        "score": {key: score[key] for key in metrics},
        "localization_oracle_at_0.5": {key: ceiling[key] for key in metrics},
        "recall_matched_counts": {key: vals.tolist() for key, vals in sorted(counts.items())},
        "prediction_counts_at_iou_0.50": dict(errors),
        "saturated_images": sum(len(pred) == 100 for pred in preds.values()),
    }


def main():
    gts = load_ground_truth_dir("data/work/val_labels")
    paths = [Path(line) for line in Path("data/work/val.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    extensions = {path.stem: path.suffix.lower()[1:] for path in paths}
    report = {"area_boundaries": BUCKETS, "recall_iou_thresholds": IOUS, "runs": {}}
    for name in RUNS:
        directory = Path("runs/pred") / name / "labels"
        if directory.is_dir():
            preds = load_predictions_dir(directory, max_dets=100)
            result = summarize(preds, gts, extensions)
            report["runs"][name] = result
            print(name, result["score"], "oracle", result["localization_oracle_at_0.5"], flush=True)
    (ROOT / "p0_diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
