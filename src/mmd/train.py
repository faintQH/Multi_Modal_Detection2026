"""三模态目标检测训练入口。

流程：
1. 按 yaml 构建 7 通道模型；
2. 把 COCO 预训练 YOLO11 权重端口化（见 ``mmd.pretrained``）；
3. 落盘一个 fp32 的 init 检查点作为起点（必须落盘：ultralytics 的 ``YOLO.train()``
   在 ``self.ckpt`` 为空时会用 yaml 重建模型，从而丢掉端口化权重）；
4. 调用 ultralytics 训练器，输出到 ``runs/train/<name>``。

用法示例：
    python -m mmd.train --cfg configs/yolo11s-mmdv2.yaml --data data/work/mmd2026.yaml \
        --name e1_v2s_640 --epochs 150 --imgsz 640 --batch 8
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 训练/增强只走 CPU（见 baseline/ultralytics/data/augment.py 的说明）：OpenCV 5 的
# OpenCL 路径在内存紧张时会让 warpAffine 返回 cv2.UMat，dataloader worker 直接崩溃。
try:
    import cv2

    cv2.ocl.setUseOpenCL(False)
except Exception:  # noqa: BLE001
    pass

DEFAULT_MMD_AUG: dict = {
    "augment": True,
    "jitter": {
        "hgain": 0.015,
        "sgain": 0.7,
        "vgain": 0.4,
        "ir_gain": 0.15,
        "ir_gamma": 0.2,
        "ir_shift": 0.0,
        "depth_quant": 3,
        "depth_hole": 0.05,
        "p": 0.5,
    },
    "modality_dropout": {"p_rgb": 0.03, "p_ir": 0.08, "p_depth": 0.08},
}


def ensure_mmd_aug(data_yaml: Path, enabled: bool = True, **overrides) -> dict:
    """把三模态专用增强配置写进数据集 yaml 的 ``mmd:`` 段。

    ultralytics 的数据集 yaml 允许附加键，``YOLO3ModalDataset.build_transforms`` 会读取它。
    """
    import yaml as _yaml

    cfg = _yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if not enabled:
        cfg["mmd"] = {"augment": False}
    else:
        mmd = deepcopy(DEFAULT_MMD_AUG)
        jitter = dict(mmd["jitter"])
        drop = dict(mmd["modality_dropout"])
        for k, v in overrides.items():
            if v is None:
                continue
            if k in jitter:
                jitter[k] = v
            elif k in drop:
                drop[k] = v
            else:
                mmd[k] = v
        mmd["jitter"], mmd["modality_dropout"] = jitter, drop
        cfg["mmd"] = mmd
    data_yaml.write_text(_yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return cfg["mmd"]


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="三模态目标检测训练")
    p.add_argument("--cfg", default="configs/yolo11s-mmdv2.yaml", help="模型结构 yaml")
    p.add_argument("--data", default="data/work/mmd2026.yaml", help="数据集 yaml")
    p.add_argument("--weights", default="weights/yolo11s.pt", help="COCO 预训练权重；传空串表示从头训练")
    p.add_argument("--name", default="exp", help="实验名")
    p.add_argument("--project", default="runs/train", help="输出根目录")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--optimizer", default="auto")
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--mixup", type=float, default=0.15)
    p.add_argument("--close-mosaic", type=int, default=15)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--translate", type=float, default=0.1)
    p.add_argument("--degrees", type=float, default=0.0)
    p.add_argument("--shear", type=float, default=0.0)
    p.add_argument("--perspective", type=float, default=0.0)
    p.add_argument("--fliplr", type=float, default=0.5)
    p.add_argument("--flipud", type=float, default=0.0)
    p.add_argument("--box", type=float, default=7.5)
    p.add_argument("--cls", type=float, default=0.5)
    p.add_argument("--dfl", type=float, default=1.5)
    p.add_argument("--cache", default="disk", choices=["ram", "disk", "none"])
    p.add_argument("--rect", action="store_true", default=False)
    p.add_argument("--no-plots", action="store_true", default=False, help="关闭绘图（云上弱网时避免下载字体、也省时间）")
    p.add_argument("--multi-scale", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-mmd-augment", action="store_true", help="关闭三模态专用增强（消融用）")
    p.add_argument("--jitter-p", type=float, default=None)
    p.add_argument("--ir-shift", type=float, default=None)
    p.add_argument("--depth-hole", type=float, default=None)
    p.add_argument("--drop-ir", type=float, default=None)
    p.add_argument("--drop-depth", type=float, default=None)
    p.add_argument("--resume", default="", help="从某个 last.pt 继续训练")
    p.add_argument(
        "--init-from",
        default="",
        help="从本项目自己训好的检查点初始化（不恢复 epoch/优化器），用于换分辨率/换增强的微调",
    )
    p.add_argument("--dry-run", action="store_true", help="只构建并打印模型，不训练")
    return p


def _save_init_ckpt(model, path: Path) -> Path:
    """把端口化后的模型存成 ultralytics 可识别的 fp32 检查点。"""
    import torch

    from ultralytics import __version__

    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": deepcopy(model).float(),
        "epoch": -1,
        "best_fitness": None,
        "training_results": None,
        "optimizer": None,
        "train_args": {},
        "date": datetime.now().isoformat(),
        "version": __version__,
    }
    torch.save(ckpt, path)
    return path


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))

    # 断点续训：ultralytics 需要 resume=<last.pt 路径>，并从 ckpt 里恢复 epochs/data/优化器状态
    if args.resume:
        from ultralytics import YOLO

        resume_path = (ROOT / args.resume) if not Path(args.resume).is_absolute() else Path(args.resume)
        if not resume_path.is_file():
            print(f"[train] 找不到续训检查点: {resume_path}")
            return 2
        print(f"[train] 从 {resume_path} 续训")
        YOLO(str(resume_path)).train(
            resume=str(resume_path),
            device=args.device,
            workers=args.workers,
            imgsz=args.imgsz,
            batch=args.batch,
            cache=False if args.cache == "none" else args.cache,
            plots=not args.no_plots,
            verbose=True,
        )
        # 续训同样要把 best.pt 复制到 runs/models，方便后续推理脚本引用
        run_dir = resume_path.parent.parent
        best = run_dir / "weights" / "best.pt"
        if best.is_file():
            dst = ROOT / "runs" / "models"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, dst / f"{run_dir.name}.pt")
            print(f"[train] 最佳权重已复制: {dst / (run_dir.name + '.pt')}")
        return 0

    from mmd.pretrained import build_ported_model, ensure_reference_weights, summarize_port

    cfg_path = (ROOT / args.cfg).resolve()
    data_path = (ROOT / args.data).resolve()
    out_dir = (ROOT / args.project) / args.name

    if not cfg_path.is_file():
        print(f"[train] 找不到模型配置: {cfg_path}")
        return 2
    if not data_path.is_file():
        print(f"[train] 找不到数据配置: {data_path}（先运行 python -m mmd.prepare）")
        return 2

    weights_path = None
    if args.weights and args.weights.lower() not in {"none", "scratch", "null"}:
        weights_path = ROOT / args.weights
        if not weights_path.is_file():
            weights_path = ensure_reference_weights(Path(args.weights).name, ROOT / "weights")
        print(f"[train] 预训练权重: {weights_path}")
    else:
        print("[train] 不使用预训练权重（从头训练）")

    print(f"[train] 构建模型: {cfg_path.name}")
    model = build_ported_model(cfg_path, weights_path, verbose=True)
    print(f"[train] {summarize_port(model)}")

    mmd_cfg = ensure_mmd_aug(
        data_path,
        enabled=not args.no_mmd_augment,
        **{
            "p": args.jitter_p,
            "ir_shift": args.ir_shift,
            "depth_hole": args.depth_hole,
            "p_ir": args.drop_ir,
            "p_depth": args.drop_depth,
        },
    )
    print(f"[train] 三模态增强配置: {mmd_cfg}")

    if args.dry_run:
        import torch

        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 7, args.imgsz, args.imgsz))
        print("[train] dry-run 前向通过, 输出类型:", type(out).__name__)
        return 0

    if args.init_from:
        # 用本项目自己训好的权重做"换分辨率/换增强"的微调：模型结构从 ckpt 自带 yaml 重建
        from ultralytics import YOLO

        init_path = (ROOT / args.init_from) if not Path(args.init_from).is_absolute() else Path(args.init_from)
        if not init_path.is_file():
            print(f"[train] 找不到初始化权重: {init_path}")
            return 2
        print(f"[train] 从 {init_path} 微调（不恢复优化器状态）")
        YOLO(str(init_path)).train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            warmup_epochs=args.warmup_epochs,
            cos_lr=True,
            patience=args.patience,
            mosaic=args.mosaic,
            mixup=args.mixup,
            close_mosaic=args.close_mosaic,
            scale=args.scale,
            translate=args.translate,
            degrees=args.degrees,
            shear=args.shear,
            perspective=args.perspective,
            fliplr=args.fliplr,
            flipud=args.flipud,
            box=args.box,
            cls=args.cls,
            dfl=args.dfl,
            cache=False if args.cache == "none" else args.cache,
            rect=args.rect,
            seed=args.seed,
            amp=True,
            project=str(ROOT / args.project),
            name=args.name,
            exist_ok=True,
            plots=not args.no_plots,
            val=True,
            verbose=True,
            pretrained=False,
        )
        best = out_dir / "weights" / "best.pt"
        if best.is_file():
            dst = ROOT / "runs" / "models"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, dst / f"{args.name}.pt")
            print(f"[train] 最佳权重已复制: {dst / (args.name + '.pt')}")
        return 0

    init_ckpt = _save_init_ckpt(model, out_dir / "init_port.pt")
    print(f"[train] 初始检查点: {init_ckpt}")

    from ultralytics import YOLO

    yolo = YOLO(str(init_ckpt))
    train_kwargs = dict(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        cos_lr=True,
        patience=args.patience,
        mosaic=args.mosaic,
        mixup=args.mixup,
        close_mosaic=args.close_mosaic,
        scale=args.scale,
        translate=args.translate,
        degrees=args.degrees,
        shear=args.shear,
        perspective=args.perspective,
        fliplr=args.fliplr,
        flipud=args.flipud,
        box=args.box,
        cls=args.cls,
        dfl=args.dfl,
        cache=False if args.cache == "none" else args.cache,
        rect=args.rect,
        seed=args.seed,
        amp=True,
        project=str(ROOT / args.project),
        name=args.name,
        exist_ok=True,
        plots=not args.no_plots,
        val=True,
        verbose=True,
        pretrained=False,
        resume=bool(args.resume),
        model=args.resume or str(init_ckpt),
    )
    if args.multi_scale:
        train_kwargs["multi_scale"] = True

    print(f"[train] 开始训练 → {out_dir}")
    yolo.train(**train_kwargs)

    best = out_dir / "weights" / "best.pt"
    if best.is_file():
        dst = ROOT / "runs" / "models"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dst / f"{args.name}.pt")
        print(f"[train] 最佳权重已复制: {dst / (args.name + '.pt')}")

    summary = {
        "name": args.name,
        "cfg": str(cfg_path),
        "weights": str(weights_path) if weights_path else None,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "best": str(best),
        "results": str(out_dir / "results.csv"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[train] 完成:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
