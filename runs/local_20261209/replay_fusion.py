"""Reproduce the existing ensemble and run source-aware fusion ablations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from cache_views import CACHE, MODELS, SCALES
from diagnose import corners, matches
from replay_saved import decay_duplicates
from mmd.metrics import evaluate, load_ground_truth_dir, load_predictions_dir
from mmd.predict import _iou_matrix, xyxy_to_cxcywh_norm
from mmd.submission import sanitize_predictions, write_results

ROOT = Path(__file__).resolve().parent
FUSION_IOU = 0.75


def load_view(path):
    with np.load(path, allow_pickle=False) as data:
        stems = data["stems"].tolist()
        shapes = data["shapes"]
        boxes = np.split(data["boxes"].astype(np.float64), data["counts"].cumsum()[:-1])
    return {stem: (boxes[index], shapes[index]) for index, stem in enumerate(stems)}


def clusters(rows):
    """Use the original score-ordered WBF assignment. Return candidate row IDs."""
    order = np.argsort(-rows[:, 4], kind="stable")
    for label in np.unique(rows[:, 5]):
        indices = order[rows[order, 5] == label]
        members = []
        reps = np.empty((len(indices), 4))
        weights = np.empty(len(indices))
        weighted_sums = np.empty((len(indices), 4))
        areas = np.empty(len(indices))
        for index in indices:
            box, score = rows[index, :4], rows[index, 4]
            size = len(members)
            if size:
                lo = np.maximum(box[:2], reps[:size, :2])
                hi = np.minimum(box[2:], reps[:size, 2:])
                extent = np.maximum(hi - lo, 0.0)
                intersection = extent[:, 0] * extent[:, 1]
                box_area = np.prod(np.maximum(box[2:] - box[:2], 0.0))
                ious = intersection / np.maximum(box_area + areas[:size] - intersection, 1e-9)
                closest = int(ious.argmax())
            else:
                closest = 0
            if size and ious[closest] >= FUSION_IOU:
                members[closest].append(index)
                weights[closest] += score
                weighted_sums[closest] += box * score
                reps[closest] = weighted_sums[closest] / weights[closest]
                areas[closest] = np.prod(np.maximum(reps[closest, 2:] - reps[closest, :2], 0.0))
            else:
                members.append([index])
                reps[size] = box
                weights[size] = score
                weighted_sums[size] = box * score
                areas[size] = np.prod(np.maximum(box[2:] - box[:2], 0.0))
        for group in members:
            yield label, np.asarray(group, dtype=int)


def model_reps(rows, sources, num_scales):
    """One score per model; scales support coordinate estimates within that model."""
    representatives = []
    for src in np.unique(sources):
        chunk = rows[sources == src]
        # A single view contributes at most one box to a cluster.
        _, first = np.unique(chunk[:, 6], return_index=True)
        chunk = chunk[first]
        score = chunk[:, 4]
        box = np.average(chunk[:, :4], weights=score, axis=0)
        representatives.append([*box, score.mean() * np.sqrt(len(score) / num_scales), src])
    return np.asarray(representatives)


def fusion_rows(boxes, model_ids, scales, height, width):
    num_models = len(set(model_ids))
    model_weights = np.ones(num_models)
    model_weights[model_ids.index("e6_m960")] = 1.25
    options = ("original", "model_vote", "model_weighted", "model_agreement")
    output = {name: [] for name in options}
    for label, members in clusters(boxes):
        rows = boxes[members]
        if len(members) == 1:
            row = rows[0]
            coords, conf, source = row[:4], row[4], int(row[7])
            vote = conf / np.sqrt(len(scales))
            output["original"].append([*coords, conf / (num_models * len(scales)), label])
            output["model_vote"].append([*coords, vote / num_models, label])
            output["model_weighted"].append([*coords, vote * model_weights[source] / model_weights.sum(), label])
            agreement = min(1.0, np.prod(np.maximum(coords[2:] - coords[:2], 0.0)) / 1e-9)
            output["model_agreement"].append([*coords, vote / num_models * (0.8 + 0.2 / num_models) * agreement, label])
            continue
        scores = rows[:, 4]
        original_box = np.average(rows[:, :4], weights=scores, axis=0)
        original_score = scores.mean() * min(1.0, len(rows) / (num_models * len(scales)))
        output["original"].append([*original_box, original_score, label])
        votes = model_reps(rows, rows[:, 7], len(scales))
        raw_score = votes[:, 4]
        weighted_score = raw_score * model_weights[votes[:, 5].astype(int)]
        vote_box = np.average(votes[:, :4], weights=raw_score, axis=0)
        weighted_box = np.average(votes[:, :4], weights=weighted_score, axis=0)
        overlap = _iou_matrix(vote_box[None, :], votes[:, :4])[0]
        agreement = np.average(overlap, weights=raw_score)
        output["model_vote"].append([*vote_box, raw_score.sum() / num_models, label])
        output["model_weighted"].append([*weighted_box, weighted_score.sum() / model_weights.sum(), label])
        # Mild preference for support from more than one independent model.
        model_fraction = len(votes) / num_models
        agreement_score = raw_score.sum() / num_models * (0.8 + 0.2 * model_fraction) * agreement
        output["model_agreement"].append([*vote_box, agreement_score, label])

    for name, rows in output.items():
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
        output[name] = sanitize_predictions(
            xyxy_to_cxcywh_norm(rows[:, :4], width, height), rows[:, 4], rows[:, 5], max_boxes=300
        )[0]
    original = output["original"]
    reranked = decay_duplicates(original)
    output["duplicate_decay"] = reranked[np.argsort(-reranked[:, 5], kind="stable")]
    return output


def top_cap_recall(preds, gt):
    result = {cap: np.zeros(2, dtype=int) for cap in (100, 300)}
    for stem, labels in gt.items():
        rows = preds[stem]
        sizes = labels[:, 3] * labels[:, 4]
        ious = _iou_matrix(corners(rows), corners(labels))
        ious[rows[:, 0, None] != labels[None, :, 0]] = -1
        for cap, counts in result.items():
            chosen = matches(rows[:cap], labels, ious[:cap], 0.50)
            counts += (np.sum(chosen >= 0), np.sum(sizes[chosen[chosen >= 0]] < 0.0005))
    return {cap: row.tolist() for cap, row in result.items()}


def process_image(task):
    stem, boxes, models, scales, shape = task
    return stem, fusion_rows(boxes, models, scales, *shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--scales", nargs="+", choices=SCALES, type=int, default=SCALES)
    parser.add_argument('--name', default='p1')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    gt = load_ground_truth_dir("data/work/val_labels")
    views = [
        (mi, si, load_view(CACHE / f"{model}_{scale}.npz"))
        for mi, model in enumerate(args.models)
        for si, scale in enumerate(args.scales)
    ]
    output = {}
    start = time.monotonic()
    def tasks():
        for stem in sorted(gt):
            parts = []
            for model, scale, view in views:
                boxes, shape = view[stem]
                parts.append(np.column_stack((boxes, np.full(len(boxes), scale), np.full(len(boxes), model))))
            yield stem, np.concatenate(parts), args.models, args.scales, shape

    def collect(results):
        for count, (stem, result) in enumerate(results, 1):
            for name, rows in result.items():
                output.setdefault(name, {})[stem] = rows
            if count % 50 == 0:
                print(f"Fuse {count}/{len(gt)} ({time.monotonic() - start:.1f}s)", flush=True)

    if args.workers == 1:
        collect(map(process_image, tasks()))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            collect(pool.map(process_image, tasks(), chunksize=5))
    report = {
        "models": args.models,
        "scales": args.scales,
        "stage_seconds": time.monotonic() - start,
        "original_saturation_test": top_cap_recall(output["original"], gt),
        "results": {},
    }
    for name, preds in output.items():
        folder = ROOT / args.name / name
        top100 = {stem: rows[:100] for stem, rows in preds.items()}
        write_results(top100, sorted(gt), folder / "labels")
        final_preds = load_predictions_dir(folder / "labels")
        report["results"][name] = evaluate(final_preds, gt)
        print(name, *(round(report["results"][name][metric], 6) for metric in ("mAP50_95", "mAP50", "mAP75")), flush=True)
    scores = report["results"]
    report["baseline_delta"] = {
        key: row["mAP50_95"] - scores["original"]["mAP50_95"] for key, row in scores.items()
    }

    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    (ROOT / args.name / "metrics.json").write_text(json.dumps(report, indent=2, default=encode), encoding="utf-8")


if __name__ == "__main__":
    main()




