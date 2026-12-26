# 面向城市场景的视觉多模态目标检测

项目融合可见光、红外和深度图像，使用 YOLO11、D-FINE 和两阶段检测器进行整图与切片检测，通过加权框融合生成[最终预测文件](final/results.zip)。

## 1. 入口与目录

| 路径 | 作用 |
|---|---|
| pipeline.py | 准备划分、检查权重、整图及切片推理、融合、验证、生成提交文件 |
| train.py | 按依赖关系启动训练任务，每个阶段使用独立进程 |
| src/mmd | 三模态数据处理、预训练迁移、YOLO 训练、检测指标、结果格式与校验 |
| baseline/ultralytics | 项目使用的定制版 YOLO，含七通道读取、融合模块和数据增强 |
| configs、splits | 模型结构、数据增强配置、按文件名保存的原始及分组划分，含平衡采样的重复项 |
| runs/local_20261209 | 各分支的训练和融合源文件。此目录含 Python 实现，运行前请保留 |
| tests | 数据、模型、增强、指标和结果格式测试 |
| weights.sha256 | 原实验权重的相对路径与 SHA-256，供核对版本 |

下文用 R 代表 runs/local_20261209。该目录下的 p4_mixup 为关闭 MixUp 的续训，p10_model_ablation 与 replay_fusion.py、replay_saved.py 负责加权框融合和重复框衰减。p16_high_iou 负责标签、原图和面积指标，p20_native_tiles 提供 768 切片训练与推理。p21_fusion、p22_coco5 提供共享读取和批处理。p24_dfine、p25_28 实现 D-FINE。p29_31 包含五通道 Faster R-CNN、级联检测、Swin-T 和最终切片分支。历史目录编号只用于定位代码。

## 2. 运行环境

在 Windows 64 位、Python 3.13、PyTorch 2.8.0 和 torchvision 0.23.0 环境开发。训练及推理需要 NVIDIA CUDA，部分脚本使用 Windows 防休眠接口。建议解压到可写、较短的英文目录。下列 PowerShell 命令在源码根目录执行。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py pipeline.py check
~~~

按本机驱动选择适配的 CUDA 版本。入口优先使用包内的 ultralytics。check 列出推理所需权重及缺失项。源码包不含数据、权重、预测缓存和二进制加速库。缺少权重时可阅读代码和运行基础测试，完整预测需恢复下列文件。只有公共预训练权重时，需要先完成数据训练。

## 3. 数据准备

将数据解压至以下路径，同一场景的三种图像文件名一致，标签与图像同名、扩展名为 .txt。

~~~text
data/raw/Train2000/
    visible/    infrared/    depth/    labels/
data/raw/Test1000/
    visible/    infrared/    depth/
~~~

执行 `python pipeline.py setup`，从 splits 重建当前机器的清单与 data/work/mmd2026.yaml。换目录后重新执行。早期训练按 1600/400 划分，后期把验证集中与训练集共享序列前缀的 67 张移回训练集，按 1667/333 分组。验证集曾用于选型，结果用于版本间比较。

## 4. 权重位置

从头训练需要以下公共预训练文件。请使用可信来源，核对文件版本。当前实现构造模型时仍会加载表中最后四个文件，验证和测试也需要它们。

| 文件 | 预训练来源 |
|---|---|
| weights/yolo11s.pt、weights/yolo11m.pt | Ultralytics YOLO11 COCO |
| R/p24_dfine/coco.pth | [D-FINE-S COCO](https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_s_coco.pth) |
| R/p25_28/medium.pth | [D-FINE-M COCO](https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_m_coco.pth) |
| R/p29_31/faster.pth | [Faster R-CNN ResNet50 FPN V2](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth) |
| R/p29_31/swin34.pth | [OpenMMLab Swin-T Mask R-CNN COCO](https://download.openmmlab.com/mmdetection/v2.0/swin/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco_20210906_131725-bacf6f7b.pth) |

最终推理使用下列 17 组权重。两个 m18.pt 对应不同分辨率，必须分目录保存。

| 目录 | 权重 |
|---|---|
| runs/models | e1_v2s_640.pt、e2_v2s_960.pt、e4_p2w_800.pt、e5_rect1280.pt、e6_m960.pt、e7_s1280.pt |
| R/p4_mixup/mixup_off/weights | last.pt |
| R/p20_native_tiles/e6_native768/weights | last.pt |
| R/p25_28 | s18.pt、m18.pt |
| R/p29_31 | m18.pt、faster6.pt、faster12.pt、cascade3.pt、cascade6.pt、swin6.pt、tile36_6.pt |

## 5. 训练

~~~powershell
& $py pipeline.py setup
& $py train.py all --plan
& $py train.py all
~~~

--plan 只打印命令。all 用于全新训练目录，耗时较长。已有最终权重可跳过训练。单独运行可用 `python train.py 阶段名`，请按下面的顺序满足前置依赖。较大模型的原始批量适用于更大显存，可按设备调整 train.py 中的批量。

1. e1、e2、e4、e5、e6、e7 训练独立 YOLO 版本。mixup 从 E6 关闭 MixUp 续训。早期训练使用平衡采样清单。
2. crops 从原始三模态数据生成切片和 design.json。yolo_tile 从 E6 微调。Swin 切片复用同一份裁剪计划。
3. s640 先生成 p24_dfine/epoch18.pt，随后运行 s960。m640 先生成 p25_28/m18.pt，随后运行 m960。原实验 m960 第 12 轮中断后从 EMA 权重恢复并重建优化器，medium.py 在存在 p29_31/m12.pt 时按该方式恢复。
4. faster 训练 12 轮，cascade 读取 faster12.pt 并训练两级新增检测头。swin 使用 Swin-T 骨干端到端训练 12 轮。swin_tile 读取 swin12.pt 和 crops 的裁剪计划，使用 1645 张切片与 440 张整图续训 6 轮。

训练入口按保留的实验参数整理。硬件、随机增强、断点恢复和软件版本会影响重训结果。重现原提交优先使用原权重。

## 6. 验证、预测与打包

~~~powershell
& $py pipeline.py check
& $py pipeline.py val
& $py pipeline.py test
~~~

- val 读取 333 张验证图，写出 outputs/val/metrics.json 和 labels，包含整体、小目标、中大目标的 mAP、AP50、AP75、AP90。
- test 读取 1000 张测试图，生成 outputs/test/results.zip，并将自检结果写入 outputs/test/metrics.json。
- 两个命令按需生成各自的 cache。中断后重跑会复用完整的分支缓存。切换模型权重或数据前，先将相应的 outputs/val 或 outputs/test 目录改名保留，避免沿用旧结果。
- 可通过 `python pipeline.py test --stage swin_tile` 运行单分支，缓存齐全后执行 `python pipeline.py test --stage merge`。场景名可替换为 val。支持的阶段见 --help。
- 七个 YOLO 整图模型使用 800、960、1152、1280 四种尺度和 TTA，E5 额外运行 640，得到 29 组预测。另有 8 组五通道整图预测，最多两组 768 原生切片预测。切片重叠率 25%，边缘过滤 6 像素，分类别 NMS 阈值 0.60。按类以 IoU 0.75 加权融合，衰减重复框得分，每张最多 100 框。
- 每行输出 class_id cx cy width height confidence，坐标与宽高均归一化。每张图对应一个文本文件，全部位于 ZIP 根目录。

## 7. 核验与代码来源

~~~powershell
& $py tests/test_metrics.py
& $py tests/test_submission.py
& $py tests/test_dataio.py
& $py tests/test_model.py
~~~

整理版已用 1 张真实测试图跑通全部 39 组预测，并用原实验缓存回放 333 张验证图和 1000 张测试图。没有重新训练全部模型。使用原实验缓存回放整理后的融合函数，1000 份文本与最终提交逐字节一致。ZIP 时间戳可能不同。

保留定制 Ultralytics 代码及 D-FINE 源码，许可证见 baseline/LICENSE 和 R/p24_dfine/up/LICENSE。两阶段模型使用 torchvision 实现。默认采用 Python 版 WBF，p21_fusion/clusters.cpp 是可选加速实现。
