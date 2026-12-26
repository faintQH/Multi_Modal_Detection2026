"""数据准备 + 合成数据模块的纯 assert 测试。

直接运行::

    python tests\\test_dataio.py

覆盖：
1. 合成数据集三模态文件名/尺寸一致，标签可解析回框且与绘制框误差 < 1e-6；
2. prepare 划分同 seed 幂等、不同 seed 不同，且 val 覆盖全部类别；
3. 非法标签行可被识别；
4. 缺失模态可被报告，无数据时优雅返回。
"""

from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from mmd import prepare, synth  # noqa: E402

TOL = 1e-6
CLASS_IDS = set(range(prepare.NUM_CLASSES))
SPLIT_DIRS = {"train": "Train2000", "test": "Test1000"}


# ---------------------------------------------------------------------------
# 测试工具
# ---------------------------------------------------------------------------


def _new_tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix="mmd_dataio_"))


def _imread(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    assert data.size > 0, f"空文件：{path}"
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    assert image is not None, f"无法解码：{path}"
    return image


def _read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    """独立于 prepare 的极简标签解析，用于交叉验证。"""
    boxes: list[tuple[int, float, float, float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        assert len(parts) == 5, f"标签字段数异常：{line!r}"
        boxes.append((int(parts[0]), *(float(v) for v in parts[1:])))
    return boxes


def _silent(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


# ---------------------------------------------------------------------------
# 测试 1：合成数据布局 + 标签往返精度
# ---------------------------------------------------------------------------


def test_synth_layout_and_label_roundtrip() -> None:
    tmp = _new_tmp()
    try:
        data_dir = tmp / "synth"
        manifest = synth.generate_dataset(
            data_dir,
            n_train=24,
            n_test=6,
            img_size=192,
            seed=3,
            noise="none",
        )
        counts = {"train": 24, "test": 6}
        for split, dirname in SPLIT_DIRS.items():
            split_dir = data_dir / dirname
            modality_stems: dict[str, set[str]] = {}
            for modality in ("visible", "infrared", "depth"):
                files = sorted((split_dir / modality).glob("*.png"), key=lambda p: p.name)
                assert len(files) == counts[split], f"{split}/{modality} 数量错误"
                assert files[0].name == "000001.png"
                assert files[-1].name == f"{counts[split]:06d}.png"
                modality_stems[modality] = {p.stem for p in files}
                for path in files:
                    image = _imread(path)
                    assert image.shape[0] == 192 and image.shape[1] == 192, f"尺寸错误：{path}"
                    if modality == "depth":
                        assert image.ndim == 2, f"合成 depth 应为单通道：{path}"
                    else:
                        assert image.ndim == 3 and image.shape[2] == 3, f"应为三通道：{path}"
            # 三模态文件名（stem）完全一致
            assert modality_stems["visible"] == modality_stems["infrared"] == modality_stems["depth"]
            label_stems = {p.stem for p in (split_dir / "labels").glob("*.txt")}
            assert label_stems == modality_stems["visible"], f"{split} 标签与图片主名不一致"

        # 标签能解析回绘制框，误差 < 1e-6
        sample_map = {(row["split"], row["stem"]): row for row in manifest["samples"]}
        max_error = 0.0
        for split, dirname in SPLIT_DIRS.items():
            labels_dir = data_dir / dirname / "labels"
            for label_path in sorted(labels_dir.glob("*.txt")):
                row = sample_map[(split, label_path.stem)]
                parsed = _read_labels(label_path)
                assert len(parsed) == len(row["boxes"]), f"{label_path} 框数量不一致"
                for got, expected in zip(parsed, row["boxes"]):
                    assert got[0] == expected["cls"]
                    for value, key in zip(got[1:], ("cx", "cy", "w", "h")):
                        error = abs(value - expected[key])
                        max_error = max(max_error, error)
                        assert error < TOL, f"{label_path} {key} 误差 {error} 超过 {TOL}"
        assert max_error < TOL

        # 类别覆盖 12 类
        assert set(manifest["classes"]) == CLASS_IDS

        # yaml 可被 pyyaml 解析，字段齐全
        yaml_path = data_dir / "synth.yaml"
        assert yaml_path.is_file()
        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        assert meta["channels"] == 7
        assert meta["nc"] == 12
        assert set(meta["names"]) == CLASS_IDS
        assert meta["names"][9] == "garbage can"
        for key in ("path", "train", "val", "test"):
            assert Path(meta[key]).is_absolute(), f"yaml {key} 不是绝对路径"
        assert "\\" not in meta["train"], "yaml 路径应使用正斜杠"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 测试 2：划分幂等 + 类别覆盖
# ---------------------------------------------------------------------------


def test_prepare_split_reproducible_and_covers_classes() -> None:
    tmp = _new_tmp()
    try:
        raw = tmp / "raw"
        synth.generate_dataset(raw, n_train=40, n_test=10, img_size=160, seed=7, noise="none")

        report_a = _silent(prepare.run_prepare, raw, tmp / "work_a", val_ratio=0.25, seed=42, sample=5)
        report_b = _silent(prepare.run_prepare, raw, tmp / "work_b", val_ratio=0.25, seed=42, sample=0)
        report_c = _silent(prepare.run_prepare, raw, tmp / "work_c", val_ratio=0.25, seed=43, sample=0)

        train_a = (tmp / "work_a" / "train.txt").read_text(encoding="utf-8")
        val_a = (tmp / "work_a" / "val.txt").read_text(encoding="utf-8")
        train_b = (tmp / "work_b" / "train.txt").read_text(encoding="utf-8")
        val_b = (tmp / "work_b" / "val.txt").read_text(encoding="utf-8")
        train_c = (tmp / "work_c" / "train.txt").read_text(encoding="utf-8")
        val_c = (tmp / "work_c" / "val.txt").read_text(encoding="utf-8")

        # 同 seed 幂等（不同输出目录、不同 --sample 也不影响划分）
        assert train_a == train_b
        assert val_a == val_b
        # 不同 seed 结果不同
        assert (train_a, val_a) != (train_c, val_c)

        lines_train = [line for line in train_a.splitlines() if line]
        lines_val = [line for line in val_a.splitlines() if line]
        assert set(lines_train).isdisjoint(lines_val), "train/val 存在重叠"
        all_images = sorted(
            str(p.resolve()).replace("\\", "/")
            for p in (raw / "Train2000" / "visible").glob("*.png")
        )
        assert sorted(lines_train + lines_val) == all_images, "划分未覆盖全部带标签图片"
        assert all(Path(line).is_absolute() for line in lines_train + lines_val)
        assert all("\\" not in line for line in lines_train + lines_val)

        # 类别覆盖：val 覆盖数据集中出现的所有类别
        split_info = report_a["split"]
        assert split_info["n_total"] == 40
        assert split_info["n_train"] + split_info["n_val"] == 40
        assert split_info["missing_classes_in_val"] == []
        assert set(split_info["classes_in_val"]) == CLASS_IDS
        assert set(report_b["split"]["classes_in_val"]) == CLASS_IDS

        # 同 seed 的 report 划分字段（除耗时外）一致
        assert report_a["split"] == report_b["split"]

        # yaml 使用绝对路径列表，且 train/val 列表文件存在
        meta = yaml.safe_load((tmp / "work_a" / "mmd2026.yaml").read_text(encoding="utf-8"))
        assert meta["channels"] == 7
        assert meta["nc"] == 12
        assert meta["path"] == raw.resolve().as_posix()
        assert meta["train"] == (tmp / "work_a" / "train.txt").resolve().as_posix()
        assert meta["val"] == (tmp / "work_a" / "val.txt").resolve().as_posix()
        assert Path(meta["train"]).is_file() and Path(meta["val"]).is_file()
        assert Path(meta["test"]).is_dir()
        assert meta["names"][0] == "person" and meta["names"][11] == "tricycle"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 测试 3：非法标签行 + 缺失模态
# ---------------------------------------------------------------------------


def test_invalid_labels_and_missing_modality() -> None:
    tmp = _new_tmp()
    try:
        raw = tmp / "raw"
        synth.generate_dataset(raw, n_train=8, n_test=3, img_size=128, seed=11, noise="none")
        train_dir = raw / "Train2000"
        label_path = sorted((train_dir / "labels").glob("*.txt"))[0]

        invalid_lines = [
            "0 0.5 0.5 0.2",  # 只有 4 个字段
            "99 0.5 0.5 0.1 0.1",  # 类别越界
            "x 0.5 0.5 0.1 0.1",  # 类别非数字
            "3 0.5 0.5 -0.1 0.2",  # 负宽
            "4 1.2 0.5 0.1 0.1",  # 中心点越界
        ]
        with label_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(invalid_lines) + "\n")

        # 直接解析：5 条全部被识别为非法行
        parsed = prepare.parse_label_file(label_path)
        assert len(parsed.invalid) == len(invalid_lines), parsed.invalid
        reasons = " ".join(item["reason"] for item in parsed.invalid)
        for keyword in ("字段数", "类别超出", "类别不是数字", "宽或高不为正", "中心点"):
            assert keyword in reasons, f"缺少错误原因：{keyword} / {reasons}"

        audit = prepare.audit_dataset(raw, sample=0)
        assert audit["status"] == "ok"
        integrity = audit["integrity"]["train"]
        assert integrity["labels"]["invalid_rows"]["count"] >= len(invalid_lines)
        assert integrity["paired_stems"] == 8

        # 删除一张 depth，缺失模态必须被报告
        depth_file = sorted((train_dir / "depth").glob("*.png"))[0]
        depth_stem = depth_file.stem
        depth_file.unlink()
        audit_missing = prepare.audit_dataset(raw, sample=0)
        integrity_missing = audit_missing["integrity"]["train"]
        assert integrity_missing["paired_stems"] == integrity["paired_stems"] - 1
        assert integrity_missing["missing_modalities"]["depth"]["count"] >= 1
        assert depth_stem in integrity_missing["missing_modalities"]["depth"]["samples"]
        assert integrity_missing["unpaired_files"]["count"] >= 2  # visible + infrared 各一个未配对文件

        # 无数据：优雅返回 no_data，不抛异常
        empty = tmp / "empty"
        empty.mkdir()
        none_report = prepare.audit_dataset(empty, sample=0)
        assert none_report["status"] == "no_data"
        assert none_report["discovery"]["splits"] == {}
        assert none_report["warnings"]
        result = _silent(prepare.run_prepare, empty, tmp / "out", seed=0)
        assert result["status"] == "no_data"
        assert not (tmp / "out").exists(), "无数据时不应创建输出目录"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 测试入口
# ---------------------------------------------------------------------------


TESTS = (
    ("合成数据布局与标签往返", test_synth_layout_and_label_roundtrip),
    ("划分幂等与类别覆盖", test_prepare_split_reproducible_and_covers_classes),
    ("非法标签与缺失模态", test_invalid_labels_and_missing_modality),
)


def main() -> int:
    if not sys.stdout.isatty():
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    failures = 0
    print(f"[mmd tests] 开始，共 {len(TESTS)} 项")
    for name, test in TESTS:
        started = time.perf_counter()
        try:
            test()
        except Exception:  # noqa: BLE001 - 测试入口需要捕获并汇报所有失败
            failures += 1
            print(f"[FAIL] {name} ({time.perf_counter() - started:.2f}s)")
            traceback.print_exc()
        else:
            print(f"[PASS] {name} ({time.perf_counter() - started:.2f}s)")
    if failures:
        print(f"[mmd tests] {failures}/{len(TESTS)} 项失败")
        return 1
    print(f"[mmd tests] 全部 {len(TESTS)} 项通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
