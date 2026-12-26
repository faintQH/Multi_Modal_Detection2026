"""把 COCO 预训练的 YOLO11 检测权重迁移到 7 通道三模态模型。

动机：本赛题只有 2000 张训练图，从头训练（baseline 的 ``pretrained=False``）会浪费大量
COCO 上学到的通用表征。7 通道输入使第一个卷积层维度不匹配，无法直接 ``load_state_dict``；
本模块做"结构对齐 + 逐层拷贝"，并对第一个融合层做等价的通道变换：

* RGB 支路：直接继承 COCO stem 的 3 通道卷积核（权重完全一致）。
* IR 支路：红外图是三通道灰度等价输入，令新卷积核 ``w' = mean_c(w_c)`` 后复制三份，
  则对"三通道相同"的输入，输出与原 stem 完全一致（保持预训练响应尺度）。
* Depth 支路：单通道几何图，令 ``w' = sum_c(w_c)``，同样保持响应尺度。

其余层按前向顺序做"类型匹配 + 形状匹配"的逐参数拷贝；不匹配的（例如 Detect 的分类头
因为类别数不同）自动跳过。融合模块里的注意力参数保持随机初始化。
"""

from __future__ import annotations

from pathlib import Path

import torch

__all__ = ["ensure_reference_weights", "port_pretrained", "build_ported_model", "summarize_port"]


def ensure_reference_weights(name: str = "yolo11s.pt", dest_dir: str | Path = "weights") -> Path:
    """确保 ``dest_dir/name`` 存在（必要时从 ultralytics 官方资源下载），返回绝对路径。"""
    from ultralytics.utils.downloads import attempt_download_asset

    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / name
    if not target.is_file():
        attempt_download_asset(str(target))
    if not target.is_file():
        raise FileNotFoundError(f"无法获取预训练权重: {target}")
    return target


def _copy_state(dst: torch.nn.Module, src: torch.nn.Module) -> tuple[int, int]:
    """把 src 中与 dst 同名且同形状的参数逐个拷进 dst。返回 (拷贝数, 跳过数)。"""
    d = dst.state_dict()
    s = src.state_dict()
    copied = skipped = 0
    with torch.no_grad():
        for k, v in s.items():
            if k in d and d[k].shape == v.shape:
                d[k].copy_(v)
                copied += 1
            else:
                skipped += 1
    return copied, skipped


def _init_fusion_from_stem(fusion: torch.nn.Module, stem: torch.nn.Module) -> None:
    """用 COCO 的 3 通道 stem 初始化融合模块的 RGB/IR/Depth 三个支路。"""
    conv_src = stem.conv if hasattr(stem, "conv") else stem
    w = conv_src.weight.detach().clone()  # (c2, 3, k, k)
    b = conv_src.bias.detach().clone() if conv_src.bias is not None else None

    with torch.no_grad():
        # RGB：原样
        rgb = fusion.conv_rgb
        rgb.conv.weight.copy_(w)
        if b is not None and rgb.conv.bias is not None:
            rgb.conv.bias.copy_(b)
        if hasattr(stem, "bn") and hasattr(rgb, "bn"):
            rgb.bn.load_state_dict(stem.bn.state_dict())

        # IR：三通道灰度等价 -> 输入通道维取均值后复制 3 份
        ir = fusion.conv_ir
        ir.conv.weight.copy_(w.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1))
        if b is not None and ir.conv.bias is not None:
            ir.conv.bias.copy_(b)
        if hasattr(stem, "bn") and hasattr(ir, "bn"):
            ir.bn.load_state_dict(stem.bn.state_dict())

        # Depth：单通道几何 -> 输入通道维求和
        dp = fusion.conv_depth
        dp.conv.weight.copy_(w.sum(dim=1, keepdim=True))
        if b is not None and dp.conv.bias is not None:
            dp.conv.bias.copy_(b)
        if hasattr(stem, "bn") and hasattr(dp, "bn"):
            dp.bn.load_state_dict(stem.bn.state_dict())


_SKIP_TYPES = {"Identity", "ModalityReinject"}
_FUSION_TYPES = {"TriFusionV2", "ThreeModalFusion"}


def port_pretrained(model: torch.nn.Module, ref: torch.nn.Module, verbose: bool = True) -> dict:
    """把参考模型（3 通道 COCO YOLO11）的权重迁移到 ``model``（7 通道三模态模型）。

    只按"前向顺序 + 模块类型"对齐，不做任何下标假设，因此对插入/删除层是安全的。

    Args:
        model: 待填充的三模态模型（``YOLO(...).model``，即 DetectionModel）。
        ref: 参考模型（``YOLO("yolo11s.pt").model``）。
        verbose: 是否打印逐层迁移报告。

    Returns:
        dict: {"matched": 层数, "unmatched": [...], "copied_params": int, "skipped_params": int}
    """
    ours = list(model.model)
    refs = list(ref.model)

    j = 0
    matched = 0
    unmatched: list[str] = []
    copied_total = skipped_total = 0
    reports: list[str] = []

    for i, m in enumerate(ours):
        name = type(m).__name__
        if name in _SKIP_TYPES:
            continue
        if name in _FUSION_TYPES and j == 0:
            _init_fusion_from_stem(m, refs[0])
            reports.append(f"{i:>3} {name:<16} <- ref[0] stem (rgb/ir/depth 通道变换)")
            j = 1
            matched += 1
            continue
        if j >= len(refs):
            unmatched.append(f"{i}:{name}")
            continue
        if type(refs[j]).__name__ != name:
            found = next((k for k in range(j, len(refs)) if type(refs[k]).__name__ == name), None)
            if found is None:
                unmatched.append(f"{i}:{name}")
                continue
            j = found
        c, s = _copy_state(m, refs[j])
        copied_total += c
        skipped_total += s
        reports.append(f"{i:>3} {name:<16} <- ref[{j}] ({c} tensors)")
        matched += 1
        j += 1

    n_our_layers = len(ours)
    reports.append(
        f"未匹配的参考层: {[type(r).__name__ for r in refs[j:]] if j < len(refs) else '无'}"
    )

    if verbose:
        print("[port] 逐层迁移：")
        for r in reports:
            print("  " + r)
        print(f"[port] 共匹配 {matched}/{n_our_layers} 层，拷贝 {copied_total} 个张量，跳过 {skipped_total} 个（形状不匹配）")

    return {
        "matched": matched,
        "unmatched": unmatched,
        "copied_params": copied_total,
        "skipped_params": skipped_total,
    }


def build_ported_model(cfg_path: str | Path, weights_path: str | Path | None = None, verbose: bool = True):
    """按 yaml 构建三模态模型，并把 COCO 权重端口化进去。

    Args:
        cfg_path: 模型结构 yaml（``configs/mmd11_v2s.yaml`` 等）。
        weights_path: COCO 权重路径；None 表示不迁移（从头训练）。
        verbose: 打印报告。

    Returns:
        ultralytics.nn.tasks.DetectionModel: 已完成初始化的模型。
    """
    from ultralytics import YOLO

    model = YOLO(str(cfg_path), task="detect").model
    if weights_path is None:
        return model

    ref = YOLO(str(weights_path), task="detect").model
    if ref.yaml.get("ch", 3) != 3:
        raise ValueError(f"参考权重必须是 3 通道模型，实际 ch={ref.yaml.get('ch')}")
    ref_scale = ref.yaml.get("scale") or ""
    our_scale = model.yaml.get("scale") or ""
    if ref_scale and our_scale and ref_scale != our_scale:
        raise ValueError(
            f"预训练权重的尺度（{ref_scale}）与模型结构尺度（{our_scale}）不一致，无法逐层迁移。"
            f"请改用 weights/yolo11{our_scale}.pt，或换成与权重同尺度的结构 yaml。"
        )
    port_pretrained(model, ref, verbose=verbose)
    return model


def summarize_port(model: torch.nn.Module) -> str:
    """返回"参数量 + 已初始化参数"的可读摘要，便于日志。"""
    total = sum(p.numel() for p in model.parameters())
    return f"params={total / 1e6:.2f}M"
