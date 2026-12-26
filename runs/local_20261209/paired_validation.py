"""Estimate paired validation noise with approximate filename-based scene groups."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from mmd.metrics import (
    _clip_gt_boxes, _match_image, evaluate, load_ground_truth_dir, load_predictions_dir,
)

N_CLASSES = 12
IOU = np.asarray([i / 100 for i in range(50, 100, 5)])
RECALL = np.linspace(0, 1, 101)


def group_key(stem):
    # Use the filename prefix when the final field looks like a frame ID.
    # Plain numeric names are singletons since they have no visible sequence field.
    match = re.fullmatch(r"(.+)_\d+", stem)
    return match[1] if match else stem


def prepare(preds, gt, stems, groups):
    gt_counts = np.zeros((groups.max() + 1, N_CLASSES), dtype=int)
    grouped = [[] for _ in range(N_CLASSES)]
    for stem, group in zip(stems, groups):
        labels = _clip_gt_boxes(gt[stem])
        labels = labels[(labels[:, 3] > 0) & (labels[:, 4] > 0)]
        label_cls = labels[:, 0].astype(int)
        gt_counts[group] += np.bincount(label_cls, minlength=N_CLASSES)
        pred = preds[stem]
        pred_cls = pred[:, 0].astype(int)
        tp = _match_image(pred, labels, pred_cls, label_cls, N_CLASSES, IOU)
        for cls in np.unique(pred_cls):
            select = pred_cls == cls
            grouped[cls].append(np.column_stack((pred[select, 5], np.full(select.sum(), group), tp[select])))
    results = []
    for pieces in grouped:
        rows = np.concatenate(pieces) if pieces else np.empty((0, 2 + len(IOU)))
        ordered = rows[np.argsort(-rows[:, 0], kind="stable")]
        results.append((ordered[:, 1].astype(int), ordered[:, 2:].astype(bool)))
    return gt_counts, results


def map_for_draw(gt_counts, classes, group_weights):
    positives = group_weights @ gt_counts
    metrics = np.full(N_CLASSES, np.nan)
    for cls, (group_ids, tp) in enumerate(classes):
        if not positives[cls]:
            continue
        weights = group_weights[group_ids]
        active = weights > 0
        counts = np.cumsum(weights[active])
        if not counts.size:
            metrics[cls] = 0.0
            continue
        true = np.cumsum(tp[active] * weights[active, None], axis=0)
        precision = true / counts[:, None]
        envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
        recall = true / positives[cls]
        samples = []
        for col in range(recall.shape[1]):
            idx = np.searchsorted(recall[:, col], RECALL, side="left")
            values = np.zeros(len(RECALL))
            keep = idx < len(counts)
            values[keep] = envelope[idx[keep], col]
            samples.append(values)
        metrics[cls] = np.mean(samples)
    return np.nanmean(metrics), np.nanmean(metrics[:11])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=120)
    args = parser.parse_args()
    gt = load_ground_truth_dir("data/work/val_labels")
    stems = sorted(gt)
    _, groups = np.unique([group_key(stem) for stem in stems], return_inverse=True)
    count = int(groups.max()) + 1
    rng = np.random.default_rng(340)
    samples = [np.bincount(rng.integers(count, size=count), minlength=count) for _ in range(args.draws)]
    report = {"num_groups": count, "draws": args.draws, "results": {}}

    def measure(folder):
        preds = load_predictions_dir(folder)
        grouped = prepare(preds, gt, stems, groups)
        full = map_for_draw(*grouped, np.ones(count, dtype=int))
        expected = evaluate(preds, gt)["mAP50_95"]
        if not np.isclose(full[0], expected, atol=1e-7, rtol=0):
            raise RuntimeError(f"Bootstrap data does not reproduce the evaluator: {full[0]} != {expected}")
        observed = np.array([map_for_draw(*grouped, weights) for weights in samples])
        return full, observed

    base, base_draws = measure(args.base)
    for folder in args.candidate:
        score, draws = measure(folder)
        delta = draws - base_draws
        info = {
            "score": score[0], "delta": score[0] - base[0],
            "delta_without_tricycle": score[1] - base[1],
            "paired_95_interval": np.percentile(delta[:, 0], [2.5, 97.5]).tolist(),
            "paired_95_interval_without_tricycle": np.percentile(delta[:, 1], [2.5, 97.5]).tolist(),
        }
        report["results"][str(folder)] = info
        print(folder.parent.name, info, flush=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
