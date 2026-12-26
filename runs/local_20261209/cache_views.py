"""Cache the original validation predictions before WBF and top-100."""
import argparse
from pathlib import Path
import time

import numpy as np

from mmd.predict import collect_predictions

MODELS = (
    "e6_m960", "e7_s1280", "e2_v2s_960",
    "e1_v2s_640", "e4_p2w_800", "e5_rect1280",
)
SCALES = (640, 800, 960, 1152, 1280)
VAL = Path("data/work/val.txt").resolve()
CACHE = Path(__file__).resolve().parent / "views"


def use_verified_input_cache():
    """Use byte-verified, full-resolution input caches for this process only."""
    from ultralytics.data import loaders, multimodal

    stamp = CACHE.parent / "input_cache_verified.txt"
    expected = VAL.read_text(encoding="utf-8").splitlines()
    checked = stamp.read_text(encoding="utf-8").splitlines()
    normalize = lambda values: {Path(value).resolve() for value in values if value.strip()}
    if normalize(expected) != normalize(checked):
        raise RuntimeError("The disk cache stamp does not cover this validation set.")
    paths = {path: path.with_suffix(".npy") for path in normalize(checked)}

    def load_cached(filename):
        path = paths[Path(filename).resolve()]
        return np.load(path, allow_pickle=False)

    loaders.read_three_modal_image = load_cached
    multimodal.read_three_modal_image = load_cached


def use_microbatches(size):
    """Leave the original letterbox and NMS batches intact, split only forward passes."""
    import torch
    from ultralytics.models.yolo.detect import DetectionPredictor

    original = DetectionPredictor.inference

    def inference(predictor, batch, *args, **kwargs):
        if len(batch) <= size:
            return original(predictor, batch, *args, **kwargs)
        chunks = []
        for part in batch.split(size):
            prediction = original(predictor, part, *args, **kwargs)
            chunks.append(prediction[0] if isinstance(prediction, (list, tuple)) else prediction)
        return torch.cat(chunks, dim=0)

    DetectionPredictor.inference = inference


def main():
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--verified-input-cache", action="store_true")
    parser.add_argument('--microbatch', type=int, default=0)
    args = parser.parse_args()
    if args.verified_input_cache:
        use_verified_input_cache()
    if args.microbatch:
        use_microbatches(args.microbatch)
    CACHE.mkdir(exist_ok=True)
    expected = {Path(line).stem for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()}
    settings = argparse.Namespace(
        conf=0.001, iou=0.7, max_det=300, augment=True, device="0", batch=8, limit=0
    )
    for name in args.models:
        model = None
        for scale in SCALES:
            target = CACHE / f"{name}_{scale}.npz"
            if target.is_file():
                continue
            if model is None:
                model = YOLO(str(Path("runs/models") / f"{name}.pt"), task="detect")
            start = time.monotonic()
            print(f"Start {name} @ {scale}", flush=True)
            view = collect_predictions(model, str(VAL), scale, settings)
            if view.keys() != expected:
                raise RuntimeError(f"Unexpected stems for {target.name}: {len(view)} / {len(expected)}")
            stems = sorted(view)
            counts = np.array([len(view[stem][1]) for stem in stems])
            shapes = np.asarray([view[stem][3] for stem in stems])
            boxes = np.concatenate([
                np.column_stack(view[stem][:3]).astype(np.float32) for stem in stems
            ])
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, stems=stems, counts=counts, shapes=shapes, boxes=boxes)
            temporary.replace(target)
            print(f"Saved {name} @ {scale}: {len(boxes)} boxes, {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()




