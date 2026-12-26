"""纯 assert 的评测模块测试，可直接运行::

    python tests\test_metrics.py

不依赖 pytest；覆盖 101 点 AP 的手算值、全数据集 PR 汇总、无 GT 类、
空预测、top-100 截断、稳定排序、GT clip / 预测不 clip、目录读取校验等。
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

import numpy as np

# 允许从仓库根目录直接运行，而不需要先安装 src/mmd。
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from mmd.metrics import (  # noqa: E402
    IOU_THRESHOLDS,
    NUM_CLASSES,
    evaluate,
    evaluate_dirs,
    format_report,
    get_last_load_report,
    load_ground_truth_dir,
    load_predictions_dir,
)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _pred(*rows: tuple[float, ...]) -> np.ndarray:
    """构造 (N, 6) 预测数组。"""
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


def _gt(*rows: tuple[float, ...]) -> np.ndarray:
    """构造 (M, 5) 标注数组。"""
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def _close(actual: float, expected: float, message: str = "") -> None:
    assert abs(float(actual) - float(expected)) < 1e-12, f"{message}: 期望 {expected!r}, 实际 {actual!r}"


def _single_gt() -> np.ndarray:
    """一张图里一个类别 0 的目标（0.4..0.6 的正方形）。"""
    return _gt((0.0, 0.5, 0.5, 0.2, 0.2))


# ---------------------------------------------------------------------------
# 基础 AP：完美 / 漏检 / 多检 / 不重叠 / IoU=0.5
# ---------------------------------------------------------------------------


def test_perfect_single_box() -> None:
    """单图单框完美预测：所有阈值 AP=1。"""
    res = evaluate({"img": _pred((0.0, 0.5, 0.5, 0.2, 0.2, 0.9))}, {"img": _single_gt()})
    assert res["mAP50_95"] == 1.0
    assert res["mAP50"] == 1.0
    assert res["mAP75"] == 1.0
    assert res["per_class_ap50_95"][0] == 1.0
    assert res["per_class_ap50"][0] == 1.0
    assert int(res["per_class_counts"][0]) == 1
    assert res["num_images"] == 1
    assert res["num_pred_boxes"] == 1
    assert res["num_gt_boxes"] == 1
    assert res["iou_thresholds"] == IOU_THRESHOLDS


def test_perfect_but_missing_one_box() -> None:
    """2 个 GT，只预测对 1 个（IoU=1，置信度 0.9）。

    手算：检测按置信度排序后只有一个 TP，npos=2。
      recall = [0.5], precision = [1.0]
      recall >= r 的最大 precision：
        r ∈ {0, 0.01, ..., 0.50} -> 1（51 个点）
        r ∈ {0.51, ..., 1.00}   -> 0（50 个点）
      AP = 51 / 101 = 0.5049504950...
    10 个 IoU 阈值下 IoU 均为 1，所以 AP50-95 也等于 51/101。
    """
    gts = {"img": _gt((0.0, 0.25, 0.5, 0.2, 0.2), (0.0, 0.75, 0.5, 0.2, 0.2))}
    preds = {"img": _pred((0.0, 0.25, 0.5, 0.2, 0.2, 0.9))}
    res = evaluate(preds, gts)
    expected = 51.0 / 101.0
    _close(res["per_class_ap50_95"][0], expected, "漏检 AP50-95")
    _close(res["per_class_ap50"][0], expected, "漏检 AP50")
    _close(res["mAP50_95"], expected, "漏检 mAP")


def test_high_confidence_false_positive() -> None:
    """1 个 GT，完美 TP（conf=0.9）+ 一个更高置信度的无重叠 FP（conf=0.99）。

    手算：排序后 FP, TP：
      recall    = [0, 1]
      precision = [0, 1/2]
      包络      = [1/2, 1/2]
    101 个 recall 阈值上的 precision 全为 0.5（r=0 取包络第 0 点），
    所以 AP = 0.5，且与 IoU 阈值无关。
    """
    gts = {"img": _single_gt()}
    preds = {
        "img": _pred(
            (0.0, 0.1, 0.1, 0.05, 0.05, 0.99),  # 远离 GT 的 FP
            (0.0, 0.5, 0.5, 0.2, 0.2, 0.9),  # TP
        )
    }
    res = evaluate(preds, gts)
    _close(res["per_class_ap50_95"][0], 0.5, "高置信 FP AP50-95")
    _close(res["per_class_ap50"][0], 0.5, "高置信 FP AP50")
    _close(res["mAP50_95"], 0.5, "高置信 FP mAP")


def test_no_overlap_gives_zero_ap() -> None:
    """预测框与 GT 完全不重叠：所有阈值 AP=0。"""
    gts = {"img": _single_gt()}
    preds = {"img": _pred((0.0, 0.1, 0.1, 0.05, 0.05, 0.99))}
    res = evaluate(preds, gts)
    assert res["mAP50_95"] == 0.0
    assert res["mAP50"] == 0.0
    assert res["mAP75"] == 0.0
    assert res["per_class_ap50_95"][0] == 0.0
    assert res["per_class_ap50"][0] == 0.0


def test_iou_exactly_half() -> None:
    """IoU 恰为 0.5：AP50=1，AP75=0，AP50-95=0.1。

    GT  : cx=0.5, cy=0.5, w=1.0, h=1.0  -> [0,1]x[0,1]
    pred: cx=0.75, cy=0.5, w=0.5, h=1.0 -> [0.5,1]x[0,1]
    inter = 0.5, union = 1.0 + 0.5 - 0.5 = 1.0，IoU = 0.5。
    10 个阈值中只有 0.50 满足 >=，故 AP50-95 = 1/10 = 0.1。
    """
    gts = {"img": _gt((0.0, 0.5, 0.5, 1.0, 1.0))}
    preds = {"img": _pred((0.0, 0.75, 0.5, 0.5, 1.0, 0.9))}
    res = evaluate(preds, gts)
    _close(res["per_class_ap50"][0], 1.0, "IoU=0.5 的 AP50")
    _close(res["per_class_ap50_95"][0], 0.1, "IoU=0.5 的 AP50-95")
    assert res["per_class_ap50_95"][0] > 0.0
    assert res["mAP75"] == 0.0


# ---------------------------------------------------------------------------
# 全局 PR 汇总 vs 每图平均
# ---------------------------------------------------------------------------


def test_global_pr_not_per_image_average() -> None:
    """两图合并必须"全数据集统一算 PR"，而不是"每图 AP 再平均"。

    图 a: 1 GT，TP(conf=0.8)                      -> 单图 AP = 1
    图 b: 1 GT，TP(conf=0.9) + FP(conf=0.95)      -> 单图 AP = 0.5
    每图平均 = (1 + 0.5) / 2 = 0.75

    全局拼接后按 conf 排序：FP(b,0.95), TP(b,0.9), TP(a,0.8)，npos=2：
      recall    = [0,   0.5, 1]
      precision = [0,   0.5, 2/3]
      包络      = [2/3, 2/3, 2/3]
    AP = 2/3 ≈ 0.6667（与 0.75 明显不同）。
    """
    gts = {"a": _single_gt(), "b": _single_gt()}
    preds = {
        "a": _pred((0.0, 0.5, 0.5, 0.2, 0.2, 0.8)),
        "b": _pred(
            (0.0, 0.1, 0.1, 0.05, 0.05, 0.95),  # FP
            (0.0, 0.5, 0.5, 0.2, 0.2, 0.9),  # TP
        ),
    }
    res = evaluate(preds, gts)
    _close(res["mAP50_95"], 2.0 / 3.0, "全局 PR 的 mAP50-95")
    _close(res["per_class_ap50"][0], 2.0 / 3.0, "全局 PR 的 AP50")
    assert abs(res["mAP50_95"] - 0.75) > 0.05, "不应等于每图 AP 平均"


# ---------------------------------------------------------------------------
# 空 GT / 无 GT 类 / 缺 key
# ---------------------------------------------------------------------------


def test_empty_gt_dataset() -> None:
    """GT 全为空：所有类别 AP=-1，mAP=0，计数为 0。"""
    gts = {"a": np.zeros((0, 5)), "b": None}
    res = evaluate({}, gts)
    assert res["mAP50_95"] == 0.0
    assert res["mAP50"] == 0.0
    assert res["mAP75"] == 0.0
    assert np.all(res["per_class_ap50_95"] == -1.0)
    assert np.all(res["per_class_ap50"] == -1.0)
    assert np.all(res["per_class_counts"] == 0)
    assert res["num_images"] == 2
    assert res["num_gt_boxes"] == 0
    assert res["num_pred_boxes"] == 0


def test_class_without_gt_is_excluded_from_mean() -> None:
    """类别 1 无 GT：其 AP 保留为 -1、不计入 mAP；类别 0 完美 -> mAP=1。"""
    gts = {"img": _single_gt()}
    preds = {"img": _pred((0.0, 0.5, 0.5, 0.2, 0.2, 0.9))}
    res = evaluate(preds, gts)
    assert int(res["per_class_counts"][0]) == 1
    assert int(res["per_class_counts"][1]) == 0
    assert res["per_class_ap50_95"][1] == -1.0
    assert res["per_class_ap50"][1] == -1.0
    _close(res["mAP50_95"], 1.0, "无 GT 类不应拉低 mAP")


def test_missing_pred_key_and_extra_pred_key() -> None:
    """preds 缺 key 按空预测处理；多出来的 key 忽略并告警。

    两图各 1 个 GT，只给图 a 一个 TP：npos=2，recall=[0.5]，
    手算 AP = 51/101；多出来的 "ghost" 不计入 num_pred_boxes。
    """
    gts = {"a": _single_gt(), "b": _single_gt()}
    preds = {
        "a": _pred((0.0, 0.5, 0.5, 0.2, 0.2, 0.9)),
        "ghost": _pred((0.0, 0.5, 0.5, 0.2, 0.2, 0.9)),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = evaluate(preds, gts)
    assert any("ghost" in str(item.message) for item in caught), "应告警多出的预测 key"
    _close(res["mAP50_95"], 51.0 / 101.0, "缺 key 的 mAP")
    assert res["num_images"] == 2
    assert res["num_pred_boxes"] == 1


# ---------------------------------------------------------------------------
# top-100 截断 / 稳定排序
# ---------------------------------------------------------------------------


def test_max_dets_truncation() -> None:
    """第 101 个框（最低置信度的 TP）被截断后不参与评测。

    构造：100 个 conf=0.9 的无重叠 FP + 1 个 conf=0.1 的 TP（第 101 个）。
      max_dets=100 -> 只剩 100 个 FP -> AP = 0
      max_dets=101 -> FP*100 后接 TP，recall=[1]，precision=[1/101]，
                      包络全为 1/101 -> AP = 1/101
    """
    gts = {"img": _single_gt()}
    fps = [(0.0, 0.1, 0.1, 0.05, 0.05, 0.9)] * 100
    tp = (0.0, 0.5, 0.5, 0.2, 0.2, 0.1)
    preds = {"img": _pred(*fps, tp)}
    res100 = evaluate(preds, gts, max_dets=100)
    assert res100["per_class_ap50_95"][0] == 0.0, "第 101 个 TP 应被截断"

    res101 = evaluate(preds, gts, max_dets=101)
    _close(res101["per_class_ap50_95"][0], 1.0 / 101.0, "不截断时的 AP")
    assert res101["num_pred_boxes"] == 101


def test_tie_break_uses_input_order() -> None:
    """同分检测按输入顺序稳定排序，会改变 TP/FP 归属。

    同 conf=0.8 的两个框：远处 FP 在前 -> FP,TP -> AP=0.5；
    完美 TP 在前 -> TP,FP -> AP=1.0。
    """
    gts = {"img": _single_gt()}
    far = (0.0, 0.1, 0.1, 0.05, 0.05, 0.8)
    perfect = (0.0, 0.5, 0.5, 0.2, 0.2, 0.8)

    res_fp_first = evaluate({"img": _pred(far, perfect)}, gts)
    _close(res_fp_first["per_class_ap50"][0], 0.5, "FP 在前的 AP")

    res_tp_first = evaluate({"img": _pred(perfect, far)}, gts)
    _close(res_tp_first["per_class_ap50"][0], 1.0, "TP 在前的 AP")


# ---------------------------------------------------------------------------
# GT clip / 预测不 clip
# ---------------------------------------------------------------------------


def test_gt_is_clipped_to_unit_square() -> None:
    """GT (cx=0.5,cy=0.5,w=2,h=2) 应被 clip 成整图；不 clip 时 IoU 只有 0.25。

    GT 原始面积 4，和 pred(1x1) 的交集 1 -> IoU=0.25 -> AP=0。
    clip 后 GT 面积 1 -> IoU=1 -> AP=1。
    """
    gts = {"img": _gt((0.0, 0.5, 0.5, 2.0, 2.0))}
    preds = {"img": _pred((0.0, 0.5, 0.5, 1.0, 1.0, 0.9))}
    res = evaluate(preds, gts)
    _close(res["per_class_ap50"][0], 1.0, "GT clip 后应完全匹配")
    assert res["mAP50_95"] == 1.0


def test_predictions_are_not_clipped() -> None:
    """预测框 [cx=0, w=0.5] 实际覆盖 x∈[-0.25,0.25]，不得 clip。

    GT x∈[0,0.5], y 全高；预测 x∈[-0.25,0.25]。
    不 clip: inter=0.25, union=0.5+0.5-0.25=0.75 -> IoU=1/3 < 0.5 -> AP=0。
    若错误地把预测 clip 到 [0,0.25]，IoU 会变成 0.5 -> AP50=1。
    """
    gts = {"img": _gt((0.0, 0.25, 0.5, 0.5, 1.0))}
    preds = {"img": _pred((0.0, 0.0, 0.5, 0.5, 1.0, 0.9))}
    res = evaluate(preds, gts)
    assert res["per_class_ap50"][0] == 0.0, "预测框不应被 clip"
    assert res["mAP50_95"] == 0.0


# ---------------------------------------------------------------------------
# 目录读取：严格 / 非严格 / 截断 / GT clip
# ---------------------------------------------------------------------------


def test_load_predictions_strict_reports_file_and_line() -> None:
    """strict=True 遇到非法行抛 ValueError，消息含文件名与行号。"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.txt"
        path.write_text("0 0.5 0.5 0.2 0.2 0.9\n0.5 0.5 0.2 0.2 0.9\n", encoding="utf-8")
        try:
            load_predictions_dir(tmp)
        except ValueError as exc:
            message = str(exc)
            assert "bad.txt" in message, message
            assert "line 2" in message, message
        else:  # pragma: no cover
            raise AssertionError("strict=True 应抛 ValueError")


def test_load_predictions_nonstrict_skips_and_reports() -> None:
    """strict=False 跳过各类非法行，统计写入 get_last_load_report()。"""
    lines = [
        "0 0.5 0.5 0.2 0.2 0.9",  # 合法
        "0 0.5 0.5 0.2 0.2",  # 字段数不足
        "12 0.5 0.5 0.2 0.2 0.9",  # class_id 越界
        "0 1.5 0.5 0.2 0.2 0.9",  # cx 越界
        "0 0.5 0.5 0.2 0.2 1.2",  # conf 越界
        "0 0.5 0.5 0.2 0.2 nan",  # NaN
        "0 0.5 0.5 0 0.2 0.9",  # w=0
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mixed.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        preds = load_predictions_dir(tmp, strict=False)
        report = get_last_load_report()
        assert report is not None
        assert preds["mixed"].shape == (1, 6)
        _close(preds["mixed"][0, 5], 0.9, "保留的合法行")
        assert report.files == 1
        assert report.lines == 7
        assert report.kept == 1
        assert report.skipped == 6
        assert len(report.issues) == 6
        joined = "\n".join(report.issues)
        assert "字段数" in joined
        assert "class_id" in joined
        assert "cx" in joined
        assert "confidence" in joined
        assert "NaN" in joined
        assert "w/h" in joined


def test_load_predictions_max_dets_and_report() -> None:
    """读取时也执行 top-k：按置信度降序保留，报告记录截断数量。"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.txt"
        path.write_text(
            "0 0.1 0.1 0.1 0.1 0.1\n0 0.2 0.2 0.1 0.1 0.9\n0 0.3 0.3 0.1 0.1 0.5\n",
            encoding="utf-8",
        )
        preds = load_predictions_dir(tmp, max_dets=2)
        report = get_last_load_report()
        assert report is not None
        assert preds["a"].shape == (2, 6)
        _close(preds["a"][0, 5], 0.9, "截断后第 1 个框")
        _close(preds["a"][1, 5], 0.5, "截断后第 2 个框")
        assert report.kept == 3
        assert report.truncated == 1


def test_load_ground_truth_dir_empty_and_clip() -> None:
    """GT 空文件 -> (0,5)；越界 GT 在读取时即被 clip。"""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "empty.txt").write_text("", encoding="utf-8")
        (Path(tmp) / "blank.txt").write_text("\n  \n", encoding="utf-8")
        (Path(tmp) / "clip.txt").write_text("0 0.5 0.5 2 2\n", encoding="utf-8")
        gts = load_ground_truth_dir(tmp)
        assert gts["empty"].shape == (0, 5)
        assert gts["blank"].shape == (0, 5)
        _close(gts["clip"][0, 3], 1.0, "GT clip 后 w")
        _close(gts["clip"][0, 4], 1.0, "GT clip 后 h")
        _close(gts["clip"][0, 1], 0.5, "GT clip 后 cx")


# ---------------------------------------------------------------------------
# 便捷入口 / 文本报告
# ---------------------------------------------------------------------------


def test_evaluate_dirs_and_json_report() -> None:
    """evaluate_dirs 读目录、评测并写出全原生类型的 JSON。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pred_dir = root / "pred"
        gt_dir = root / "gt"
        pred_dir.mkdir()
        gt_dir.mkdir()
        (gt_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (pred_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2 0.9\n", encoding="utf-8")
        report_path = root / "nested" / "report.json"
        res = evaluate_dirs(pred_dir, gt_dir, report_json=report_path)
        _close(res["mAP50_95"], 1.0, "evaluate_dirs mAP")

        payload = json.loads(report_path.read_text(encoding="utf-8"))
        assert payload["mAP50_95"] == 1.0
        assert payload["iou_thresholds"] == list(IOU_THRESHOLDS)
        assert isinstance(payload["per_class_ap50_95"], list)
        assert len(payload["per_class_ap50_95"]) == NUM_CLASSES
        assert isinstance(payload["num_images"], int)
        assert isinstance(payload["per_class_counts"][0], int)
        assert payload["per_class_ap50_95"][0] == 1.0


def test_format_report_contains_overall_and_per_class() -> None:
    """format_report 输出总体指标、逐类 AP 与 GT 数，无 GT 类显示 '-'。"""
    gts = {"img": _single_gt()}
    preds = {"img": _pred((0.0, 0.5, 0.5, 0.2, 0.2, 0.9))}
    text = format_report(evaluate(preds, gts))
    assert "mAP50-95" in text
    assert "mAP50" in text
    assert "mAP75" in text
    assert "AP50-95" in text
    assert "AP50" in text
    assert "GT" in text
    assert "无 GT" in text
    assert len(text.splitlines()) >= NUM_CLASSES


# ---------------------------------------------------------------------------
# 运行器
# ---------------------------------------------------------------------------


def main() -> int:
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001 - 测试运行器需要收集所有失败
            failures += 1
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            print(f"[PASS] {name}")

    total = len(tests)
    if failures:
        print(f"\n{failures}/{total} 个测试失败")
        return 1
    print(f"\n全部 {total} 个测试通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
