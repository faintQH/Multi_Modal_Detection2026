"""Paired local E6 continuation with a single MixUp probability change."""
import argparse
from pathlib import Path
import random
import time

import yaml

ROOT = Path(__file__).resolve().parent
EPOCHS = 6
SAMPLES = 1024
BATCH = 2
SEED = 94
CHECKPOINT = Path("runs/models/e6_m960.pt")
PROBABILITIES = {"mixup_on": 0.15, "mixup_off": 0.0}


def read_paths(path):
    return [Path(line).resolve() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare():
    source = read_paths(Path("data/work/train_bal.txt"))
    valid = read_paths(Path("data/work/val.txt"))
    assert not set(source).intersection(valid)
    selected = sorted(random.Random(SEED).sample(range(len(source)), SAMPLES))
    paths = [source[index] for index in selected]
    assert all(path.is_file() for path in paths)
    manifest = ROOT / "train.txt"
    manifest.write_text("".join(path.as_posix() + "\n" for path in paths), encoding="utf-8")
    config = yaml.safe_load(Path("data/work/mmd2026.yaml").read_text(encoding="utf-8"))
    config.pop("test", None)
    config["train"] = manifest.as_posix()
    (ROOT / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{len(paths)} sample slots, {len(set(paths))} unique images, {len(valid)} original validation images", flush=True)


def train(mode):
    import cv2
    import torch
    from ultralytics import YOLO

    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(3)
    folder = ROOT / mode
    if folder.is_dir():
        raise FileExistsError(folder)
    model = YOLO(str(CHECKPOINT), task="detect")
    start = 0.0
    count = 0

    def start_epoch(trainer):
        nonlocal start, count
        start = time.monotonic()
        count = 0
        torch.cuda.reset_peak_memory_stats()

    def progress(trainer):
        nonlocal count
        count += 1
        if count in (25, 100, 250, 450):
            peak = torch.cuda.max_memory_reserved() / 2**30
            print(
                f"LOCAL_PROGRESS mode={mode} epoch={trainer.epoch + 1} batches={count} "
                f"seconds={time.monotonic() - start:.1f} peak_reserved_GiB={peak:.2f}", flush=True,
            )

    model.add_callback("on_train_epoch_start", start_epoch)
    model.add_callback("on_train_batch_end", progress)
    model.train(
        data=str(ROOT / "data.yaml"), imgsz=960, batch=BATCH, epochs=EPOCHS,
        optimizer="AdamW", lr0=0.00005, lrf=0.25, cos_lr=True,
        warmup_epochs=0.25, nbs=16, seed=SEED,
        mosaic=1.0, mixup=PROBABILITIES[mode], close_mosaic=0,
        cache=False, workers=1, device="0", amp=True, pretrained=False,
        project=str(ROOT), name=mode, plots=False, val=True, save=True,
        save_period=-1, exist_ok=False, verbose=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", *PROBABILITIES))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        train(args.mode)
