"""Recompute the original WBF pipeline for arbitrary cached model and scale subsets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from cache_views import CACHE, MODELS, SCALES
from mmd.predict import xyxy_to_cxcywh_norm
from mmd.submission import MAX_BOXES, _format_row, sanitize_predictions
from replay_fusion import clusters, load_view
from replay_saved import decay_duplicates

P4 = ROOT.parent / "p4_mixup"
BASE = P4 / "eval/mixup_off_added/duplicate_decay/labels"
NAMES = (*MODELS, "mixup_off")
ALL_MODELS = (1 << len(NAMES)) - 1
ALL_SCALES = (1 << len(SCALES)) - 1
FULL = (ALL_MODELS, ALL_SCALES)
FIRST_PASS = (FULL, *((ALL_MODELS ^ (1 << index), ALL_SCALES) for index in range(len(NAMES))))


def tag(key):
    model_mask, scale_mask = key
    return f"models_{model_mask:03d}_scales_{scale_mask:02d}"


def archive_path(key):
    return ROOT / "replay" / f"{tag(key)}.npz"


def selected(mask, values):
    return [value for index, value in enumerate(values) if mask & (1 << index)]


def read_original_views(stems):
    paths = [CACHE / f"{model}_{scale}.npz" for model in MODELS for scale in SCALES]
    paths.extend(P4 / "views" / f"mixup_off_{scale}_tta.npz" for scale in SCALES)
    views = [load_view(path) for path in paths]
    assert len(views) == 35 and all(set(view) == set(stems) for view in views)
    return views


def fuse_subset(rows, shape, selected_views, limit=MAX_BOXES):
    fused = []
    for cid, members in clusters(rows):
        subset = rows[members]
        boxes, scores = subset[:, :4], subset[:, 4]
        if len(subset) == 1:
            box, score = boxes[0], scores[0] / selected_views
        else:
            box = np.average(boxes, weights=scores, axis=0)
            score = scores.mean() * min(1.0, len(subset) / selected_views)
        fused.append([*box, score, cid])
    height, width = shape
    fused = np.asarray(fused, dtype=float).reshape(-1, 6)
    clean, _ = sanitize_predictions(
        xyxy_to_cxcywh_norm(fused[:, :4], width, height), fused[:, 4], fused[:, 5], max_boxes=300,
    )
    decayed = decay_duplicates(clean)
    top = decayed[np.argsort(-decayed[:, 5], kind="stable")[:limit]]
    exact, _ = sanitize_predictions(top[:, 1:5], top[:, 5], top[:, 0], max_boxes=limit)
    # Cache the six-decimal representation used by the competition text format.
    exact[:, 1:] = np.round(exact[:, 1:] * 1_000_000)
    return exact.astype(np.int32)


def process_image(task):
    stem, parts, shape, subset_indices = task
    output = []
    for view_indices in subset_indices:
        rows = np.concatenate([parts[index] for index in view_indices])
        output.append(fuse_subset(rows, shape, len(view_indices)))
    return stem, output


def replay(keys, stems, workers=8):
    configurations = {
        archive_path((model_mask, scale_mask)): [
            m * len(SCALES) + s for m in selected(model_mask, range(len(NAMES))) for s in selected(scale_mask, range(len(SCALES)))
        ]
        for model_mask, scale_mask in keys
    }
    replay_views(configurations, stems, workers)


def replay_views(configurations, stems, workers=8):
    pending_configs = {path: indices for path, indices in configurations.items() if not path.is_file()}
    if not pending_configs:
        return
    begin = time.monotonic()
    views = read_original_views(stems)
    subset_indices = list(pending_configs.values())

    def tasks():
        for stem in stems:
            parts, shapes = zip(*(view[stem] for view in views))
            assert all(np.array_equal(shapes[0], shape) for shape in shapes)
            yield stem, parts, shapes[0], subset_indices

    combined = [[] for _ in pending_configs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, (stem, rows) in enumerate(pool.map(process_image, tasks(), chunksize=1), 1):
            assert stem == stems[index - 1]
            for archive, output in zip(combined, rows):
                archive.append(output)
            if index % 50 == 0:
                print(f"Replayed {index}/{len(stems)} images across {len(pending_configs)} configurations "
                      f"in {time.monotonic() - begin:.1f}s", flush=True)

    for target, rows in zip(pending_configs, combined):
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_suffix(".pending")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, stems=np.asarray(stems), counts=np.asarray(list(map(len, rows))), rows=np.concatenate(rows))
        pending.replace(target)


def load_predictions(key, stems):
    return load_archive(archive_path(key), stems)


def load_archive(path, stems):
    with np.load(path, allow_pickle=False) as archive:
        assert archive["stems"].tolist() == list(stems), path
        counts = archive["counts"]
        assert counts.shape == (len(stems),) and (counts <= MAX_BOXES).all()
        flat = archive["rows"].astype(float)
        assert counts.sum() == len(flat)
        flat[:, 1:] /= 1_000_000
    return dict(zip(stems, np.split(flat, np.cumsum(counts)[:-1])))


def write_snapshot(predictions, folder):
    """Save predictions already sanitized and rounded by the replay."""
    folder.mkdir(parents=True, exist_ok=True)
    for stem, rows in predictions.items():
        body = "".join(_format_row(row) + "\n" for row in rows)
        (folder / f"{stem}.txt").write_text(body, encoding="utf-8", newline="\n")
