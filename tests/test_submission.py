"""submission 模块测试：纯 assert，不依赖 pytest。

运行：
    D:\\workwork\\mmd2026\\.venv\\Scripts\\python.exe tests\\test_submission.py
或（本机 numpy 所在解释器）：
    python tests\\test_submission.py

测试使用 tempfile.mkdtemp() 建临时目录，结束时递归删除。
"""

from __future__ import annotations

import codecs
import importlib.util
import shutil
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "mmd" / "submission.py"


def _load_submission_module():
    """直接按文件加载，避免依赖 src/mmd/__init__.py（其它 agent 正在改它）。"""
    spec = importlib.util.spec_from_file_location("mmd_submission_under_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None, f"无法加载 {MODULE_PATH}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sub = _load_submission_module()
TEST_ROOT = Path(tempfile.mkdtemp(prefix="mmd_submission_test_"))


def _fresh_dir(name: str) -> Path:
    path = TEST_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _assert_row_in_range(row: np.ndarray) -> None:
    """检查一行 [cls,cx,cy,w,h,conf] 满足硬约束（允许 1e-9 的浮点误差）。"""
    cls_id, cx, cy, w, h, conf = (float(v) for v in row)
    assert cls_id.is_integer() and 0 <= cls_id <= 11, row
    assert 0.0 <= cx <= 1.0, row
    assert 0.0 <= cy <= 1.0, row
    assert 0.0 < w <= 1.0, row
    assert 0.0 < h <= 1.0, row
    assert 0.0 <= conf <= 1.0, row
    assert cx - w / 2 >= -1e-9, row
    assert cx + w / 2 <= 1 + 1e-9, row
    assert cy - h / 2 >= -1e-9, row
    assert cy + h / 2 <= 1 + 1e-9, row


# ---------------------------------------------------------------------------
# sanitize_predictions
# ---------------------------------------------------------------------------


def test_clamp_not_drop() -> None:
    """越界框应 clamp（cx=1.1,w=0.5 等）而不是丢弃，且统计记为 clamped。"""
    assert sub.MAX_BOXES == 100
    assert len(sub.CLASS_NAMES) == 12

    boxes = np.array(
        [
            [1.1, 0.5, 0.5, 0.4],    # 右侧越界（需求指定用例）
            [0.5, 0.5, 0.2, 0.2],    # 完全合法
            [-0.05, 0.5, 0.2, 0.2],  # 左侧轻度越界
            [0.5, 0.5, 1.5, 0.3],    # 宽度超 1
        ],
        dtype=np.float64,
    )
    confs = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float64)
    classes = np.array([3, 5, 4, 6], dtype=np.float64)

    out, stats = sub.sanitize_predictions(boxes, confs, classes)

    assert out.shape == (4, 6), out.shape
    assert [int(v) for v in out[:, 0]] == [3, 5, 4, 6]  # 按 conf 降序

    first = out[0]
    assert abs(first[0] - 3) < 1e-12
    assert abs(first[1] - 0.925) < 1e-12, first  # 原始 x 范围 [0.85,1.35] -> [0.85,1]
    assert abs(first[3] - 0.15) < 1e-12, first
    assert first[1] + first[3] / 2 <= 1 + 1e-12, first

    assert abs(out[2, 1] - 0.025) < 1e-12, out[2]  # [-0.15,0.05] -> [0,0.05]
    assert abs(out[2, 3] - 0.05) < 1e-12, out[2]
    assert abs(out[3, 3] - 1.0) < 1e-12, out[3]    # 宽度夹到 1
    assert abs(out[3, 1] - 0.5) < 1e-12, out[3]

    for row in out:
        _assert_row_in_range(row)

    assert stats["n_input"] == 4
    assert stats["n_valid"] == 4
    assert stats["n_kept"] == 4
    assert stats["n_dropped"] == 0, stats
    assert stats["n_clamped"] == 3, stats
    assert stats["drop_reasons"]["out_of_image"] == 0, stats
    assert stats["drop_reasons"]["bad_size"] == 0, stats


def test_drop_invalid() -> None:
    """NaN / 负宽 / 非法类别 / 严重越界应被丢弃并分类计数。"""
    boxes = np.array(
        [
            [0.5, 0.5, 0.2, 0.2],       # conf = NaN -> nan_inf
            [0.5, 0.5, -0.2, 0.2],      # 负宽 -> bad_size
            [0.5, 0.5, 0.2, 0.2],       # class 12 -> bad_class
            [0.5, 0.5, 0.2, 0.2],       # class 1.7 -> bad_class
            [0.5, 0.5, 0.2, 0.2],       # 合法
            [np.nan, 0.5, 0.2, 0.2],    # cx = NaN -> nan_inf
        ],
        dtype=np.float64,
    )
    confs = np.array([np.nan, 0.9, 0.9, 0.9, 0.8, 0.9], dtype=np.float64)
    classes = np.array([0, 0, 12, 1.7, 2, 5], dtype=np.float64)

    out, stats = sub.sanitize_predictions(boxes, confs, classes)

    assert out.shape == (1, 6), out
    assert int(out[0, 0]) == 2, out
    assert abs(out[0, 5] - 0.8) < 1e-12, out
    assert stats["n_dropped"] == 5, stats
    assert stats["n_valid"] == 1, stats
    assert stats["drop_reasons"] == {
        "nan_inf": 2,
        "bad_class": 2,
        "bad_size": 1,
        "out_of_image": 0,
    }, stats

    # 完全在图外 / 中心严重偏离 -> out_of_image（丢弃，而不是 clamp）
    out2, stats2 = sub.sanitize_predictions(
        np.array([[1.6, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]], dtype=np.float64),
        np.array([0.9, 0.8], dtype=np.float64),
        np.array([0, 1], dtype=np.float64),
    )
    assert out2.shape == (1, 6), out2
    assert stats2["n_dropped"] == 1
    assert stats2["drop_reasons"]["out_of_image"] == 1, stats2


def test_truncate_top100() -> None:
    """150 个框只保留 conf 最高的 100 个，且输出严格按 conf 降序。"""
    rng = np.random.default_rng(2026)
    n = 150
    boxes = np.column_stack(
        [
            rng.uniform(0.2, 0.8, n),
            rng.uniform(0.2, 0.8, n),
            rng.uniform(0.05, 0.2, n),
            rng.uniform(0.05, 0.2, n),
        ]
    )
    confs = np.linspace(0.01, 0.99, n)
    classes = rng.integers(0, 12, n).astype(np.float64)

    out, stats = sub.sanitize_predictions(boxes, confs, classes)

    assert out.shape == (100, 6), out.shape
    assert stats["n_valid"] == 150
    assert stats["n_kept"] == 100
    assert stats["n_truncated"] == 50
    assert stats["n_dropped"] == 0

    kept_conf = out[:, 5]
    assert np.all(np.diff(kept_conf) <= 1e-12), kept_conf
    expected = np.sort(confs)[-100:][::-1]
    assert np.allclose(kept_conf, expected), (kept_conf[:5], expected[:5])
    for row in out:
        _assert_row_in_range(row)


# ---------------------------------------------------------------------------
# write_results
# ---------------------------------------------------------------------------


def test_write_ensure_all() -> None:
    """3 个 stem 只有 2 个预测 -> 第 3 个写 0 字节文件，目录数量自检通过。"""
    work = _fresh_dir("write")
    out_dir = work / "txt"

    pred = {
        "img_a": np.array([[0, 0.5, 0.5, 0.2, 0.2, 0.9]], dtype=np.float64),
        "img_b": np.array(
            [
                [2, 0.3, 0.3, 0.1, 0.1, 0.4],
                [1, 0.6, 0.6, 0.2, 0.2, 0.7],
            ],
            dtype=np.float64,
        ),
    }
    stems = ["img_a", "img_b", "img_c"]

    result = sub.write_results(pred, stems, out_dir)
    assert result == {"written": 3, "empty": 1, "missing": [], "extra": []}, result

    files = sorted(p.name for p in out_dir.glob("*.txt"))
    assert files == ["img_a.txt", "img_b.txt", "img_c.txt"], files
    assert (out_dir / "img_c.txt").read_bytes() == b"", "无目标图必须是 0 字节文件"

    raw = (out_dir / "img_a.txt").read_bytes()
    assert not raw.startswith(codecs.BOM_UTF8), "不能带 UTF-8 BOM"
    assert b"\r\n" not in raw, "必须使用 LF 换行"
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == 1
    parts = lines[0].split()
    assert len(parts) == 6, lines[0]
    assert parts[0] == "0"
    assert abs(float(parts[1]) - 0.5) < 1e-9

    lines_b = (out_dir / "img_b.txt").read_text(encoding="utf-8").splitlines()
    assert [line.split()[0] for line in lines_b] == ["1", "2"], "必须按 conf 降序写"

    # ensure_all=False 时，没预测的 stem 不写文件，并在 missing 中报告。
    out_dir2 = work / "txt_no_ensure"
    result2 = sub.write_results(pred, ["img_a", "img_c"], out_dir2, ensure_all=False)
    assert result2["written"] == 1, result2
    assert result2["missing"] == ["img_c"], result2
    assert not (out_dir2 / "img_c.txt").exists()

    # 路径穿越应被拒绝。
    rejected = False
    try:
        sub.write_results({}, ["../evil"], work / "bad")
    except ValueError:
        rejected = True
    assert rejected, "带路径分隔符的 stem 必须被拒绝"


# ---------------------------------------------------------------------------
# pack_results / audit_zip
# ---------------------------------------------------------------------------


def _write_sample_txt_dir(name: str) -> tuple[Path, list[str]]:
    work = _fresh_dir(name)
    txt_dir = work / "txt"
    pred = {
        "img_a": np.array([[0, 0.5, 0.5, 0.2, 0.2, 0.9]], dtype=np.float64),
        "img_b": np.array([[3, 0.4, 0.4, 0.1, 0.1, 0.5]], dtype=np.float64),
    }
    stems = ["img_a", "img_b", "img_c"]
    sub.write_results(pred, stems, txt_dir)
    return work, stems


def test_pack_and_audit() -> None:
    """打包后 audit ok；删掉一个条目后 audit 报 missing；txt 必须在根目录。"""
    work, stems = _write_sample_txt_dir("pack")
    txt_dir = work / "txt"

    # 压缩包名必须严格为 results.zip。
    wrong_name_rejected = False
    try:
        sub.pack_results(txt_dir, work / "submission.zip", stems)
    except ValueError as exc:
        wrong_name_rejected = "results.zip" in str(exc)
    assert wrong_name_rejected, "pack_results 应拒绝非 results.zip 命名"

    zip_path = work / "results.zip"
    returned = sub.pack_results(txt_dir, zip_path, stems)
    assert Path(returned) == zip_path, returned

    audit = sub.audit_zip(zip_path, stems)
    assert audit["ok"] is True, audit
    assert audit["n_entries"] == 3, audit
    assert audit["missing"] == [] and audit["extra"] == [], audit
    assert audit["nested"] == [], audit
    assert audit["bad_lines"] == [], audit
    assert audit["n_empty"] == 1, audit  # img_c 是空文件
    assert audit["classes_used"] == {0: 1, 3: 1}, audit
    assert abs(audit["conf_min"] - 0.5) < 1e-12, audit
    assert abs(audit["conf_max"] - 0.9) < 1e-12, audit

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert set(names) == {"img_a.txt", "img_b.txt", "img_c.txt"}, names
        assert all("/" not in n and "\\" not in n for n in names), names
        assert zf.getinfo("img_c.txt").file_size == 0

    # 期望列表里多一个 stem -> pack_results 必须抛 ValueError 并点名。
    ghost_rejected = False
    try:
        sub.pack_results(txt_dir, zip_path, stems + ["ghost"])
    except ValueError as exc:
        ghost_rejected = "ghost" in str(exc)
    assert ghost_rejected, "缺少 expected stem 时应抛 ValueError"

    # 人为删掉 zip 内一个条目（重写 zip，去掉 img_b.txt）。
    with zipfile.ZipFile(zip_path) as zf:
        kept = [
            (info.filename, zf.read(info))
            for info in zf.infolist()
            if info.filename != "img_b.txt"
        ]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for member_name, data in kept:
            zf.writestr(member_name, data)

    audit2 = sub.audit_zip(zip_path, stems)
    assert audit2["ok"] is False, audit2
    assert "img_b" in audit2["missing"], audit2
    assert audit2["n_entries"] == 2, audit2
    # 空文件 img_c 不应因为为空而被记为坏行。
    assert all(name != "img_c.txt" for name, _lineno, _reason in audit2["bad_lines"]), audit2
    assert audit2["bad_lines"] == [], audit2


def test_audit_parsing_rules() -> None:
    """空行忽略、科学计数法/多余空格接受、BOM/CRLF/超 100 行只 warning。"""
    work = _fresh_dir("parse")
    txt_dir = work / "txt"
    txt_dir.mkdir()

    (txt_dir / "empty.txt").write_bytes(b"")

    many_lines = [
        f"0 0.5 0.5 0.1 0.1 {i / 149:.6f}" for i in range(150)
    ]
    (txt_dir / "many.txt").write_bytes(("\n".join(many_lines) + "\n").encode("utf-8"))

    # BOM + 空行 + 多余空格 + tab + 科学计数法
    bom_content = (
        codecs.BOM_UTF8
        + b"\n"
        + b"  0   1e-1  2E-1\t1e-1 0.1 9e-1  \n"
        + b"\n"
    )
    (txt_dir / "bom.txt").write_bytes(bom_content)

    zip_path = work / "results.zip"
    sub.pack_results(txt_dir, zip_path, ["empty", "many", "bom"])

    audit = sub.audit_zip(zip_path, ["empty", "many", "bom"])
    assert audit["ok"] is True, audit
    assert audit["bad_lines"] == [], audit
    assert audit["n_empty"] == 1, audit
    assert audit["n_entries"] == 3, audit
    assert audit["classes_used"] == {0: 151}, audit
    assert abs(audit["conf_min"] - 0.0) < 1e-12, audit
    assert abs(audit["conf_max"] - 1.0) < 1e-12, audit
    joined = "\n".join(audit["warnings"])
    assert "BOM" in joined, joined
    assert "100" in joined, joined


def test_audit_bad_lines_and_cap() -> None:
    """非法行被逐条记录（最多 50 条），空文件不算坏行。"""
    work = _fresh_dir("badlines")
    txt_dir = work / "txt"
    txt_dir.mkdir()

    bad_content = "\n".join(
        [
            "",
            "0 1e-1 2e-1 1e-1 1e-1 9e-1",  # 合法
            "1.0 0.5 0.5 0.2 0.2 0.9",     # 非整数 class
            "0 0.5 0.5 0 0.2 0.9",         # w = 0
            "0 1.2 0.5 0.2 0.2 0.9",       # cx > 1
            "0 0.5 0.5 0.2 0.2",           # 5 字段
            "0 0.5 0.5 0.2 0.2 nan",       # NaN
        ]
    )
    (txt_dir / "bad.txt").write_bytes((bad_content + "\n").encode("utf-8"))
    (txt_dir / "empty.txt").write_bytes(b"")

    # 60 行全坏，用于验证 bad_lines 最多记录 50 条。
    (txt_dir / "overflow.txt").write_bytes(
        b"x 0.5 0.5 0.2 0.2 0.9\n" * 60
    )

    zip_path = work / "results.zip"
    sub.pack_results(txt_dir, zip_path, ["bad", "empty", "overflow"])

    audit = sub.audit_zip(zip_path, ["bad", "empty", "overflow"])
    assert audit["ok"] is False, audit
    assert len(audit["bad_lines"]) == 50, len(audit["bad_lines"])
    assert audit["n_empty"] == 1, audit
    reasons = " | ".join(reason for _n, _l, reason in audit["bad_lines"])
    assert "class_id" in reasons, reasons
    assert "w/h" in reasons, reasons
    assert "cx/cy" in reasons, reasons
    assert "字段数" in reasons, reasons
    assert "NaN" in reasons, reasons
    assert all(name != "empty.txt" for name, _l, _r in audit["bad_lines"]), audit
    assert any("前 50" in w for w in audit["warnings"]), audit["warnings"]


def test_audit_nested_and_missing_zip() -> None:
    """嵌套路径被识别；完全缺失的 zip 返回 ok=False 而不是崩溃。"""
    work = _fresh_dir("nested")
    zip_path = work / "nested.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("sub/x.txt", "0 0.5 0.5 0.2 0.2 0.9\n")
        zf.writestr("y.txt", "0 0.5 0.5 0.2 0.2 0.9\n")

    audit = sub.audit_zip(zip_path, ["x", "y"])
    assert audit["ok"] is False, audit
    assert audit["nested"] == ["sub/x.txt"], audit
    assert audit["missing"] == ["x"], audit
    assert audit["extra"] == [], audit

    missing_audit = sub.audit_zip(work / "does_not_exist.zip", ["x"])
    assert missing_audit["ok"] is False, missing_audit
    assert missing_audit["warnings"], missing_audit


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


TESTS = [
    ("sanitize: 越界 clamp 而非丢弃", test_clamp_not_drop),
    ("sanitize: 非法框丢弃分类", test_drop_invalid),
    ("sanitize: 150 框截断为 top-100", test_truncate_top100),
    ("write_results: ensure_all 与 0 字节文件", test_write_ensure_all),
    ("pack/audit: 根目录、空文件、删条目报 missing", test_pack_and_audit),
    ("audit: 空行/科学计数法/BOM/超 100 行", test_audit_parsing_rules),
    ("audit: 坏行计数与 50 条上限", test_audit_bad_lines_and_cap),
    ("audit: 嵌套路径与缺失 zip", test_audit_nested_and_missing_zip),
]


def main() -> int:
    # 固定 UTF-8 输出，避免 Windows 控制台代码页把中文测试名显示成乱码。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    failed: list[str] = []
    try:
        for name, func in TESTS:
            try:
                func()
            except Exception:  # noqa: BLE001 - 测试入口需要继续跑完并汇总
                failed.append(name)
                print(f"[FAIL] {name}")
                traceback.print_exc()
            else:
                print(f"[PASS] {name}")
    finally:
        shutil.rmtree(TEST_ROOT, ignore_errors=True)

    total = len(TESTS)
    passed = total - len(failed)
    print(f"\n结果: {passed}/{total} 通过")
    if failed:
        print("失败项: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
