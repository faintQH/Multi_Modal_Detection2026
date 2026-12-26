"""实验汇总：把多次训练的 results.csv 与各次推理的 metrics.json 汇总成对比表 / Markdown 报告。

用法：
    python -m mmd.summarize --runs runs/train --preds runs/pred --out docs/EXPERIMENTS.md
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np


def read_results_csv(path: Path) -> dict | None:
    """读取 ultralytics 的 results.csv，返回最佳 epoch 与末轮指标。"""
    if not path.is_file():
        return None
    rows = list(csv.reader(path.open(encoding="utf-8")))
    rows = [r for r in rows if r and len(r) > 5]
    if len(rows) < 2:
        return None
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        try:
            data.append([float(x) for x in r])
        except ValueError:
            continue
    if not data:
        return None
    key = next((i for i, h in enumerate(header) if "mAP50-95" in h), None)
    if key is None:
        return None
    epochs = [d[0] for d in data]
    map9595 = [d[key] for d in data]
    best_i = int(np.argmax(map9595))
    map50_key = next((i for i, h in enumerate(header) if h.strip() == "metrics/mAP50(B)"), key)
    box_key = next((i for i, h in enumerate(header) if h.strip() == "train/box_loss"), None)
    cls_key = next((i for i, h in enumerate(header) if h.strip() == "train/cls_loss"), None)
    return {
        "epochs": len(data),
        "best_epoch": int(epochs[best_i]),
        "best_map50_95": float(map9595[best_i]),
        "best_map50": float(data[best_i][map50_key]) if map50_key < len(data[best_i]) else float("nan"),
        "last_map50_95": float(map9595[-1]),
        "box_loss": float(data[-1][box_key]) if box_key is not None and box_key < len(data[-1]) else float("nan"),
        "cls_loss": float(data[-1][cls_key]) if cls_key is not None and cls_key < len(data[-1]) else float("nan"),
    }


def collect_runs(runs_dir: Path) -> list[dict]:
    out = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        res = read_results_csv(d / "results.csv")
        if res is None:
            continue
        summary = {}
        sfile = d / "train_summary.json"
        if sfile.is_file():
            try:
                summary = json.loads(sfile.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                summary = {}
        mtime = (d / "results.csv").stat().st_mtime
        out.append(
            {
                "name": d.name,
                "cfg": Path(summary.get("cfg", "")).name if summary.get("cfg") else "",
                "imgsz": summary.get("imgsz", ""),
                "batch": summary.get("batch", ""),
                "pretrained": "yes" if summary.get("weights") else "no",
                **res,
                "finished": datetime.fromtimestamp(mtime).strftime("%m-%d %H:%M"),
            }
        )
    return out


def collect_preds(preds_dir: Path) -> list[dict]:
    out = []
    if not preds_dir.is_dir():
        return out
    for d in sorted(p for p in preds_dir.iterdir() if p.is_dir()):
        m = d / "metrics.json"
        if not m.is_file():
            continue
        try:
            res = json.loads(m.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        out.append(
            {
                "name": d.name,
                "map50_95": res.get("mAP50_95"),
                "map50": res.get("mAP50"),
                "map75": res.get("mAP75"),
                "images": res.get("num_images"),
                "preds": res.get("num_pred_boxes"),
            }
        )
    return out


def to_markdown(runs: list[dict], preds: list[dict]) -> str:
    lines = ["# 实验汇总", ""]
    lines.append("## 训练")
    lines.append("")
    lines.append("| 实验 | 结构 | imgsz | batch | 预训练 | epochs | best ep | best mAP50-95 | best mAP50 | last mAP50-95 | 完成 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(runs, key=lambda x: -x["best_map50_95"]):
        lines.append(
            f"| {r['name']} | {r['cfg']} | {r['imgsz']} | {r['batch']} | {r['pretrained']} | {r['epochs']} | "
            f"{r['best_epoch']} | **{r['best_map50_95']:.4f}** | {r['best_map50']:.4f} | {r['last_map50_95']:.4f} | {r['finished']} |"
        )
    if preds:
        lines += ["", "## 推理 / 评测（竞赛口径 mAP@50-95，每图 100 框）", ""]
        lines.append("| 实验 | mAP50-95 | mAP50 | mAP75 | 图像数 | 预测框 |")
        lines.append("|---|---|---|---|---|---|")
        for p in sorted(preds, key=lambda x: -(x["map50_95"] or 0)):
            lines.append(
                f"| {p['name']} | **{p['map50_95']:.4f}** | {p['map50']:.4f} | {p['map75']:.4f} | {p['images']} | {p['preds']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="实验汇总")
    p.add_argument("--runs", default="runs/train")
    p.add_argument("--preds", default="runs/pred")
    p.add_argument("--out", default="")
    args = p.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    runs = collect_runs(root / args.runs)
    preds = collect_preds(root / args.preds)
    md = to_markdown(runs, preds)
    print(md)
    if args.out:
        out = root / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
