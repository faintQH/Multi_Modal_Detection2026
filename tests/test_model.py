"""模型 / 融合模块 / 增强 / 权重迁移的单元测试。

运行：``python tests/test_model.py``。
不依赖 pytest，纯 assert。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "baseline") not in sys.path:
    sys.path.insert(0, str(ROOT / "baseline"))

from ultralytics.data.augment import ModalityDropout, TriModalJitter  # noqa: E402
from ultralytics.nn.modules.block import ModalityReinject, TriFusionV2  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402

PASSED: list[str] = []


def run(fn):
    fn()
    PASSED.append(fn.__name__)
    print(f"[PASS] {fn.__name__}")


# ---------------------------------------------------------------------------
# 融合模块
# ---------------------------------------------------------------------------
def test_fusion_v2_shape_and_gate():
    m = TriFusionV2(7, 32, k=3, s=2).eval()
    x = torch.randn(2, 7, 64, 64)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 32, 32, 32), y.shape
    # depth_gate 零初始化
    assert torch.count_nonzero(m.depth_gate) == 0

    # 门控为零时，带/不带深度残差支路的模型必须完全等价（即深度残差初始是 no-op）
    m2 = TriFusionV2(7, 32, k=3, s=2, depth_residual=False).eval()
    sd_shared = {k: v for k, v in m.state_dict().items() if k in m2.state_dict()}
    m2.load_state_dict(sd_shared, strict=False)
    with torch.no_grad():
        y2 = m2(x)
    assert torch.allclose(y, y2, atol=1e-6), "零门控时深度残差支路不应改变输出"

    # 门控打开后，深度通道必须影响输出
    with torch.no_grad():
        m.depth_gate.fill_(1.0)
        y3 = m(x.clone())
        x2 = x.clone()
        x2[:, 6:7] = 0
        y4 = m(x2)
    assert not torch.allclose(y3, y4, atol=1e-5), "门控非零时深度输入必须影响输出"


def test_fusion_v2_rejects_wrong_channels():
    m = TriFusionV2(7, 16)
    try:
        m(torch.randn(1, 3, 32, 32))
    except ValueError:
        return
    raise AssertionError("应当拒绝非 7 通道输入")


def test_reinject_identity_at_init():
    m = ModalityReinject(c1=32, c2=32, s=8, cm=16).eval()
    feat = torch.randn(2, 32, 8, 8)
    img = torch.rand(2, 7, 64, 64)
    with torch.no_grad():
        out = m([feat, img])
    assert out.shape == feat.shape
    assert torch.allclose(out, feat, atol=1e-6), "门控为零时重注入应为恒等映射"
    with torch.no_grad():
        m.gate.fill_(2.0)
        out2 = m([feat, img])
    assert not torch.allclose(out2, feat, atol=1e-6)


def test_reinject_handles_size_mismatch():
    m = ModalityReinject(c1=16, c2=16, s=8, cm=8).eval()
    feat = torch.randn(1, 16, 9, 11)  # 非 8 整除的特征图
    img = torch.rand(1, 7, 70, 90)
    with torch.no_grad():
        out = m([feat, img])
    assert out.shape == feat.shape


# ---------------------------------------------------------------------------
# 完整模型
# ---------------------------------------------------------------------------
def _pred_tensors(y):
    """推理模式下 Detect 返回 (preds, feats)，训练模式返回 list。"""
    if isinstance(y, (list, tuple)) and len(y) == 2 and isinstance(y[0], (list, tuple)):
        return list(y[0])
    return list(y)


def test_build_v2_model():
    model = DetectionModel(str(ROOT / "configs" / "yolo11s-mmdv2.yaml"), ch=7, nc=12, verbose=False).eval()
    assert model.yaml["ch"] == 7
    print(f"       scale inferred = {model.yaml.get('scale')!r}")
    assert model.yaml.get("scale") == "s", "文件名必须能让 ultralytics 推断出 s 尺度"
    head = model.model[-1]
    assert len(head.f) == 3, f"应为 3 个检测层，实际 {len(head.f)}"
    with torch.no_grad():
        y = model(torch.zeros(1, 7, 128, 128))
    assert y is not None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"       v2s params = {n_params / 1e6:.2f}M")
    assert 1e6 < n_params < 1e8


def test_build_v2_p2_model():
    model = DetectionModel(str(ROOT / "configs" / "yolo11s-mmdv2-p2.yaml"), ch=7, nc=12, verbose=False).eval()
    head = model.model[-1]
    assert len(head.f) == 4, f"P2 模型应为 4 个检测层，实际 {len(head.f)}"
    with torch.no_grad():
        y = model(torch.zeros(1, 7, 128, 128))
    assert y is not None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"       v2s_p2 params = {n_params / 1e6:.2f}M")


def _flat_tensors(obj):
    """递归收集输出结构里的所有张量（该版本 Detect 训练模式返回 dict）。"""
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _flat_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _flat_tensors(v)


def test_model_forward_backward():
    model = DetectionModel(str(ROOT / "configs" / "yolo11s-mmdv2.yaml"), ch=7, nc=12, verbose=False)
    model.train()
    x = torch.rand(1, 7, 128, 128)
    out = model(x)
    tensors = list(_flat_tensors(out))
    assert len(tensors) > 0
    loss = sum(t.float().pow(2).mean() for t in tensors)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    # 深度门控必须能拿到梯度（否则残差支路永远学不到东西）
    gate_grad = model.model[1].depth_gate.grad
    print(f"       depth_gate grad norm = {float(gate_grad.norm()):.6f}")
    assert gate_grad is not None and torch.isfinite(gate_grad).all()


# ---------------------------------------------------------------------------
# 预训练权重迁移
# ---------------------------------------------------------------------------
def test_port_pretrained_maps_stem():
    import shutil
    import tempfile

    from mmd.pretrained import port_pretrained

    # 需要用文件名让 ultralytics 推断出 s 尺度，因此复制成 yolo11s.yaml 再构建
    tmp = Path(tempfile.mkdtemp())
    ref_yaml = tmp / "yolo11s.yaml"
    shutil.copy(ROOT / "baseline/ultralytics/cfg/models/11/yolo11.yaml", ref_yaml)
    try:
        ref = DetectionModel(str(ref_yaml), ch=3, nc=80, verbose=False)
        ours = DetectionModel(str(ROOT / "configs" / "yolo11s-mmdv2.yaml"), ch=7, nc=12, verbose=False)
        assert ref.yaml.get("scale") == "s"
        stats = port_pretrained(ours, ref, verbose=False)
        assert stats["matched"] > 10, stats
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    stem = ref.model[0]
    fusion = ours.model[1]
    w = stem.conv.weight.detach()

    assert torch.allclose(fusion.conv_rgb.conv.weight, w, atol=1e-6), "RGB 支路应完全继承 stem"
    assert torch.allclose(
        fusion.conv_ir.conv.weight, w.mean(1, keepdim=True).repeat(1, 3, 1, 1), atol=1e-6
    ), "IR 支路应为通道均值复制"
    assert torch.allclose(fusion.conv_depth.conv.weight, w.sum(1, keepdim=True), atol=1e-6), "深度支路应为通道求和"
    # 主干第二层（Conv 128 s2）应与参考第一层完全一致
    assert torch.allclose(ours.model[2].conv.weight, ref.model[1].conv.weight, atol=1e-6)
    # 检测头的 box 分支形状一致，应被拷贝；分类分支类别数不同，必然不同形状
    det_ours, det_ref = ours.model[-1], ref.model[-1]
    box_ours, box_ref = det_ours.cv2.state_dict(), det_ref.cv2.state_dict()
    checked = 0
    for k, v in box_ours.items():
        if k in box_ref and box_ref[k].shape == v.shape:
            assert torch.allclose(v, box_ref[k], atol=1e-6), f"box 分支 {k} 应被拷贝"
            checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# 三模态增强
# ---------------------------------------------------------------------------
def _fake_7ch(h=64, w=64, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(10, 240, size=(h, w, 7), dtype=np.uint8)
    img[..., 6] = np.linspace(0, 255, w, dtype=np.uint8)[None, :].repeat(h, 0)
    return img


def test_jitter_keeps_shape_and_dtype():
    img = _fake_7ch()
    labels = {"img": img.copy()}
    out = TriModalJitter(p=1.0, ir_shift=2)(labels)
    assert out["img"].shape == (64, 64, 7)
    assert out["img"].dtype == np.uint8
    assert out["img"][..., 6].max() <= 255


def test_jitter_only_touches_targeted_channels():
    img = _fake_7ch()
    labels = {"img": img.copy()}
    out = TriModalJitter(hgain=0.05, sgain=0.5, vgain=0.5, ir_gain=0.0, ir_gamma=0.0,
                         ir_shift=0.0, depth_quant=0, depth_hole=0.0, p=1.0)(labels)["img"]
    assert np.array_equal(out[..., 3:], img[..., 3:]), "IR/Depth 不应被 RGB 抖动影响"
    assert not np.array_equal(out[..., :3], img[..., :3]), "RGB 应发生变化"


def test_modality_dropout_zeroes_one_modality():
    import random as _r

    _r.seed(0)
    img = _fake_7ch()
    out = ModalityDropout(p_rgb=0.0, p_ir=1.0, p_depth=0.0)({"img": img.copy()})["img"]
    assert out[..., 3:6].sum() == 0, "IR 应被整体置零"
    assert out[..., :3].sum() > 0 and out[..., 6:].sum() > 0


def test_dropout_noop_for_3ch():
    img = np.random.default_rng(0).integers(0, 255, (8, 8, 3), dtype=np.uint8)
    out = ModalityDropout(p_rgb=1.0, p_ir=1.0, p_depth=1.0)({"img": img.copy()})["img"]
    assert np.array_equal(out, img), "3 通道输入必须原样返回"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        run(fn)
    print(f"\n结果: {len(PASSED)}/{len(tests)} 通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
