# QuuDet - 统一目标检测框架

<div align="center">

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.7%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7%2B-orange.svg)](https://pytorch.org/)

**一个功能强大的 YOLO 系列目标检测框架，支持模型组件自由组合与定制**

[English](README.md) | [中文](README_Zh.md)

</div>

---

## 📋 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [支持的模型](#支持的模型)
- [环境配置](#环境配置)
- [快速开始](#快速开始)
- [详细使用指南](#详细使用指南)
  - [网络配置](#网络配置)
  - [目标检测](#目标检测)
  - [实例分割](#实例分割-yolov8-segment)
  - [旋转目标检测（OBB）](#旋转目标检测-yolov8-obb)
  - [语义分割](#语义分割)
  - [图像分类](#图像分类)
  - [姿态估计](#姿态估计模型-即将推出)
- [参数详解](#参数详解)
  - [训练参数](#训练参数)
  - [测试参数](#测试参数)
  - [推理参数](#推理参数)
  - [导出参数](#导出参数)
  - [超参数配置](#超参数配置)
- [自定义模块](#自定义模块)
- [项目结构](#项目结构)
- [参考资源](#参考资源)

---

## 📖 项目简介

**QuuDet** 是一个基于 PyTorch 的统一目标检测框架，旨在为研究人员和开发者提供一个灵活、易用的 YOLO 系列模型构建平台。该框架的核心优势在于：

1. **全系列 YOLO 模型支持** - 支持从 YOLOv1 到 YOLOv13 的所有版本
2. **组件化设计** - Backbone、Neck、Head 组件可自由拆分与组合
3. **多任务支持** - 同时支持：
   - **目标检测**：标准边界框检测
   - **图像分类**：图像级分类
4. **高度可定制** - 通过 YAML 配置文件轻松构建自定义模型架构
5. **生产就绪** - 完善的损失函数、训练策略和导出功能

---

## ✨ 核心特性

- ✅ **完整的 YOLO 系列支持**：YOLOv1, YOLOv2, YOLOv3, YOLOv4, YOLOv5, YOLOv6, YOLOv7, YOLOv8, YOLOv9, YOLOv10, YOLOv11, YOLOv12, YOLOv13
- ✅ **灵活的组件系统**：Backbone、Neck、Head 可独立配置和替换
- ✅ **多任务能力**：
  - **目标检测**：标准边界框检测
  - **图像分类**：YOLOv12-CLS 、YOLOV11-CLS 和 DarkNet53-CLS等
- ✅ **先进的损失函数**：支持 Anchor-based、SimOTA、TAL-OTA、v8SegmentationLoss、v8OBBLoss 等多种损失函数
- ✅ **丰富的训练策略**：Warm Restart、混合精度训练（Fabric）、EMA 等
- ✅ **完善的导出功能**：支持 ONNX、TensorRT、CoreML 等格式导出
---

## 🎯 支持的模型

### 目标检测模型

#### 经典 YOLO 系列

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv1 | `cfg/model/yolov1.yaml` | 首个 YOLO 版本 |
| YOLOv2 | `cfg/model/yolov2.yaml` | Anchor-based 检测 |
| YOLOv3 | `cfg/model/yolov3.yaml` | 多尺度检测 |

#### YOLOv4 系列

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv4 | `cfg/model/yolov4.yaml` | CSP 架构 |
| YOLOv4-Tiny | `cfg/model/yolov4-tiny.yaml` | 轻量级版本 |
| YOLOv4-Tiny-3L | `cfg/model/yolov4-tiny-3l.yaml` | 3层 tiny 版本 |
| YOLOv4-Tiny-3L-Slim | `cfg/model/yolov4-tiny-3l-slim.yaml` | 精简 3层 版本 |
| YOLOv4-Tiny-4L-Slim | `cfg/model/yolov4-tiny-4l-slim.yaml` | 精简 4层 版本 |

#### 现代 YOLO 系列

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv5 | `cfg/model/yolov5.yaml` | Anchor-free 检测 |
| YOLOv6 | `cfg/model/yolov6.yaml` | 工业级优化 |
| YOLOv7 | `cfg/model/yolov7.yaml` | 可训练免费赠品 |
| YOLOv7-Tiny | `cfg/model/yolov7-tiny.yaml` | 轻量级版本 |
| YOLOv8 | `cfg/model/yolov8.yaml` | 最新架构（支持 n/s/m/l/x 规模） |

#### YOLOv9 系列

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv9t | `cfg/model/yolov9t.yaml` | Tiny 版本 |
| YOLOv9s | `cfg/model/yolov9s.yaml` | Small 版本 |
| YOLOv9m | `cfg/model/yolov9m.yaml` | Medium 版本 |
| YOLOv9c | `cfg/model/yolov9c.yaml` | C 版本 |

#### YOLOv10 系列

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv10n | `cfg/model/yolov10n.yaml` | Nano 版本 |
| YOLOv10s | `cfg/model/yolov10s.yaml` | Small 版本 |
| YOLOv10m | `cfg/model/yolov10m.yaml` | Medium 版本 |
| YOLOv10l | `cfg/model/yolov10l.yaml` | Large 版本 |
| YOLOv10x | `cfg/model/yolov10x.yaml` | XLarge 版本 |

#### YOLOv11 系列

| 模型 | 配置文件                                     | 说明                                         |
|------|------------------------------------------|--------------------------------------------|
| YOLOv11 | `cfg/model/yolov11.yaml`                 | 基础版本（支持 n/s/m/l/x 规模）                      |
| YOLOv11-Efficient | `cfg/model/yolov11-efficient.yaml`       | 高效变体                                       |


#### YOLOv12 系列

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv12 | `cfg/model/yolov12.yaml` | 基础版本（支持 n/s/m/l/x 规模） |
| YOLOv12-Efficient | `cfg/model/yolov12-efficient.yaml` | 高效变体 |
| YOLOv12-Official | `cfg/model/yolov12-official.yaml` | 官方实现 |

#### YOLOv13 系列

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv13 | `cfg/model/yolov13.yaml` | 基础版本（支持 n/s/m/l/x 规模） |
| YOLOv13-Efficient | `cfg/model/yolov13-efficient.yaml` | 高效变体 |

---

#### 完整目标检测模型列表

下表列出了项目中所有可用的目标检测模型系列：

| 系列 | 配置文件 | 变体数量 | 规模 | 说明 |
|------|----------|---------|------|------|
| **YOLOv1** | `yolov1.yaml` | 1 | - | 首个 YOLO 版本 |
| **YOLOv2** | `yolov2.yaml` | 1 | - | Anchor-based 检测 |
| **YOLOv3** | `yolov3.yaml` | 1 | - | 多尺度检测 |
| **YOLOv4** | `yolov4.yaml`, `yolov4-tiny.yaml`, `yolov4-tiny-3l.yaml`, `yolov4-tiny-3l-slim.yaml`, `yolov4-tiny-4l-slim.yaml` | 5 | - | CSP 架构，包含轻量级变体 |
| **YOLOv5** | `yolov5.yaml` | 1 | - | Anchor-free 检测 |
| **YOLOv6** | `yolov6.yaml` | 1 | - | 工业级优化 |
| **YOLOv7** | `yolov7.yaml`, `yolov7-tiny.yaml` | 2 | - | 可训练免费赠品 |
| **YOLOv8** | `yolov8.yaml` | 1 | n/s/m/l/x | 最新架构 |
| **YOLOv9** | `yolov9t.yaml`, `yolov9s.yaml`, `yolov9m.yaml`, `yolov9c.yaml` | 4 | - | 多种规模变体 |
| **YOLOv10** | `yolov10n.yaml`, `yolov10s.yaml`, `yolov10m.yaml`, `yolov10l.yaml`, `yolov10x.yaml` | 5 | - | 端到端优化 |
| **YOLOv11** | `yolov11.yaml`, `yolov11-efficient.yaml`| 5 | n/s/m/l/x | 基础版 + 高效版 |
| **YOLOv12** | `yolov12.yaml`, `yolov12-efficient.yaml`, `yolov12-official.yaml` | 3 | n/s/m/l/x | 基础版 + 高效版 + 官方版变体 |
| **YOLOv13** | `yolov13.yaml`, `yolov13-efficient.yaml` | 2 | n/s/m/l/x | 基础版 + 高效版变体 |

**总计**：13 个 YOLO 系列，共 35+ 个模型配置

**说明**：
- 支持规模（n/s/m/l/x）的模型可以从单个配置文件生成 5 种规模变体（nano、small、medium、large、xlarge）
- 规模变体自动生成：使用 `--cfg cfg/model/yolov11n.yaml` 指定规模
- 每个系列可能有多个变体（efficient、EPGO、WT 等），作为独立的配置文件

---

### 实例分割模型

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv8-Segment | `cfg/model/yolov8-segment.yaml` | 实例分割，支持 mask 预测（支持 n/s/m/l/x 规模） |

**特性**：
- 使用 Proto 模块进行 mask 预测
- 支持重叠 mask
- 使用 v8SegmentationLoss 进行训练
- 所有规模（n/s/m/l/x）通过模型缩放实现

**使用方法**：
```bash
# 使用不同规模训练
python train.py --model yolov8-segment.yaml --data data.yaml  # 默认或指定规模
```

### 旋转目标检测模型（OBB）

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv8-OBB | `cfg/model/yolov8-obb.yaml` | 旋转边界框检测（支持 n/s/m/l/x 规模） |

**特性**：
- 旋转角度预测（范围 [-π/4, 3π/4]）
- 旋转边界框格式（xywhr）
- 使用 v8OBBLoss 和 probiou 计算旋转框 IoU
- RotatedTaskAlignedAssigner 用于任务对齐分配
- 所有规模（n/s/m/l/x）通过模型缩放实现

**使用方法**：
```bash
# 使用不同规模训练
python train.py --model yolov8-obb.yaml --data data.yaml  # 默认或指定规模
```

### 语义分割模型

- UNet-YK (`cfg/model/unet-yk.yaml`)
- UNet-YK-SDP (`cfg/model/unet-yk-sdp.yaml`)

### 分类模型

| 模型 | 配置文件 | 说明 |
|------|----------|------|
| YOLOv8-CLS | `cfg/model/yolov8-cls.yaml` | YOLOv8 分类（支持 n/s/m/l/x 规模） |
| YOLOv11-CLS | `cfg/model/yolov11-cls.yaml` | YOLOv11 分类 |
| YOLOv12-CLS | `cfg/model/yolov12-cls.yaml` | YOLOv12 分类 |
| DarkNet53-CLS | `cfg/model/darknet53-cls.yaml` | DarkNet53 分类骨干网络 |

### 姿态估计模型（即将推出）

- YOLOv8-Pose：关键点检测模型
- 支持人体姿态估计
- 多人关键点检测

---

### 模型选择指南

**目标检测模型选择：**
- **速度优先**：YOLOv4-Tiny, YOLOv7-Tiny, YOLOv9t, YOLOv10n, YOLOv11n
- **精度优先**：YOLOv8x, YOLOv10x, YOLOv11x, YOLOv12x, YOLOv13x
- **平衡选择**：YOLOv8m, YOLOv10m, YOLOv11m, YOLOv12m

**实例分割模型选择：**
- 使用 `yolov8-segment.yaml`，通过 scale 参数指定规模（n/s/m/l/x）

**旋转检测模型选择：**
- 使用 `yolov8-obb.yaml`，通过 scale 参数指定规模（n/s/m/l/x）

**分类模型选择：**
- **轻量级**：YOLOv8n-cls, YOLOv11-cls
- **高精度**：YOLOv8x-cls, DarkNet53-CLS

**注意**：支持规模（n/s/m/l/x）的模型可在配置文件中指定或通过命令行参数设置。

---

## 🚀 环境配置

### 系统要求

- Python 3.7+
- PyTorch 1.7.0+
- CUDA 10.2+ (GPU 训练推荐)
- Ubuntu 18.04+ / Windows 10+ / macOS 10.15+

### 安装步骤

1. **克隆仓库**
```bash
git clone https://github.com/your-repo/QuuDet.git
cd QuuDet
```

2. **安装依赖**
```bash
pip install -r requirements.txt
```

3. **验证安装**
```bash
python -c "import torch; print(torch.__version__)"
```

### 依赖包说明

| 包名 | 版本 | 用途 |
|------|------|------|
| torch | >=1.7.0, !=1.12.0 | 深度学习框架 |
| torchvision | >=0.8.1, !=0.13.0 | 视觉工具库 |
| opencv-python | >=4.1.1 | 图像处理 |
| numpy | >=1.18.5, <1.24.0 | 数值计算 |
| PyYAML | >=5.3.1 | 配置文件解析 |
| matplotlib | >=3.2.2 | 可视化 |
| tensorboard | >=2.4.1 | 训练监控 |

---

## 🎬 快速开始

### 快速参考表

| 任务 | 模型配置 | 训练命令 | 损失函数 |
|------|----------|----------|----------|
| **目标检测** | `yolov8n.yaml` | `python train.py --model yolov8n.yaml --data data.yaml` | `TalOTA-anchor-free-loss` |
| **实例分割** | `yolov8n-segment.yaml` | `python train.py --model yolov8n-segment.yaml --data data.yaml` | `v8SegmentationLoss` |
| **旋转检测（OBB）** | `yolov8n-obb.yaml` | `python train.py --model yolov8n-obb.yaml --data data.yaml` | `v8OBBLoss` |
| **图像分类** | `yolov8n-cls.yaml` | `python train_cls.py --cfg yolov8n-cls.yaml --data data/` | 分类损失 |
| **语义分割** | `unet-yk-sdp.yaml` | `python train_seg.py --cfg unet-yk-sdp.yaml --data data.yaml` | 分割损失 |

### 目标检测示例

**训练模型**
```bash
python train.py --cfg cfg/model/yolov11.yaml --data data/voc.yaml --batch-size 16 --epochs 300
```

**测试模型**
```bash
python test.py --weights runs/train/exp/weights/best.pt --data data/voc.yaml
```

**推理检测**
```bash
python detect.py --weights runs/train/exp/weights/best.pt --source inference/images
```

### 实例分割示例

**训练 YOLOv8-Segment**
```bash
python train.py --model yolov8n-segment.yaml --data data/coco-seg.yaml --batch-size 16 --epochs 300
```

### 旋转检测示例

**训练 YOLOv8-OBB**
```bash
python train.py --model yolov8n-obb.yaml --data data/dota.yaml --batch-size 16 --epochs 300
```

---

## 📚 详细使用指南

### 网络配置

#### 组件配置

组件配置文件位于 `cfg/component/` 目录，分为三类：
- **Backbone** (`cfg/component/backbone/`) - 特征提取网络
- **Neck** (`cfg/component/neck/`) - 特征融合网络
- **Head** (`cfg/component/head/`) - 检测/分割/分类头

##### Backbone 配置示例

```yaml
# yolov7-tiny-backbone.yaml
out_layer: [14, 21, 28]  # 输出层索引
activate_function: nn.LeakyReLU(0.1)  # 默认激活函数

backbone:
  # [from, number, module, args]
  # from: 输入层索引，-1表示上一层，-2表示上上层
  # number: 模块重复次数
  # module: 模块名称（定义在 models/common.py）
  # args: 模块参数（输入通道数可省略，自动计算）
  [[-1, 1, Conv, [32, 3, 2]],   # 0-P1/2: 32通道，3x3卷积，步长2
   [-1, 1, Conv, [64, 3, 2]],   # 1-P2/4: 64通道，3x3卷积，步长2
   [-1, 1, Conv, [32, 1, 1]],   # 2: 32通道，1x1卷积
   [-2, 1, Conv, [32, 1, 1]],   # 3: 使用上上层输出
   [-1, 1, Conv, [32, 3, 1]],   # 4: 3x3卷积
   [-1, 1, Conv, [32, 3, 1]],   # 5: 3x3卷积
   [[-1, -2, -3, -4], 1, Concat, [1]],  # 6: 拼接层2-5的输出
   # ... 更多层
  ]
```

##### Neck 配置示例

```yaml
# yolov7-tiny-neck.yaml
out_layer: [29, 38, 47]  # 输出层索引
activate_function: nn.LeakyReLU(0.1)

neck:
  # 使用 'in' 指定从 backbone 接收输入的位置
  # 'in' 的值根据 backbone 的输出逆序对应
  [[in, 1, Conv, [256, 1, 1]],   # 0: 接收 backbone 最后一个输出层
   [-2, 1, Conv, [256, 1, 1]],
   [-1, 1, SP, [5]],              # SP: Spatial Pyramid Pooling
   [-2, 1, SP, [9]],
   [-3, 1, SP, [13]],
   [[-1, -2, -3, -4], 1, Concat, [1]],
   [-1, 1, Conv, [256, 1, 1]],
   [[-1, -7], 1, Concat, [1]],
   [-1, 1, Conv, [256, 1, 1]],   # 8
   [-1, 1, Conv, [128, 1, 1]],
   [-1, 1, nn.Upsample, [None, 2, 'nearest']],  # 上采样
   [in, 1, Conv, [128, 1, 1]],   # 11: 接收 backbone 第二个输出层
   [[-1, -2], 1, Concat, [1]],
   # ... 更多层
  ]
```

##### Head 配置示例

```yaml
# yolo-anchor-free-head.yaml (Anchor-free 检测头)
head:
  [
    [[in], 1, V11Detect, [nc]]  # V11Detect: Anchor-free 检测头
  ]

# yolov7-head.yaml (Anchor-based 检测头)
anchors:
  - [10,13, 16,30, 33,23]   # P3/8 层 anchor
  - [30,61, 62,45, 59,119]  # P4/16 层 anchor
  - [116,90, 156,198, 373,326]  # P5/32 层 anchor

head:
  [
    [[in], 1, IDetect, [nc, anchors]]  # IDetect: Anchor-based 检测头
  ]
```

#### 模型配置

模型配置文件位于 `cfg/model/` 目录，通过组合不同组件构建完整模型：

```yaml
# yolov7-tiny.yaml
model:
  backbone:
    name: yolov7-tiny-backbone  # 组件名称
    out_layer: [14, 21, 28]     # 可覆盖组件默认输出层
    activate_function: nn.LeakyReLU(0.1)  # 可覆盖默认激活函数
  neck:
    name: yolov7-tiny-neck
    out_layer: [29, 38, 47]
    activate_function: nn.LeakyReLU(0.1)
  head:
    name: yolov7-head
    anchors:  # 可覆盖组件默认 anchors
      - [19,27, 44,40, 38,94]
      - [96,68, 86,152, 180,137]
      - [140,301, 303,264, 238,542]

# 损失函数配置
loss_function: SimOTA-anchor-loss  # 可选值:
                                   # - anchor-loss (Anchor-based 基础损失)
                                   # - SimOTA-anchor-loss (Anchor-based SimOTA 损失)
                                   # - TalOTA-anchor-free-loss (Anchor-free TAL-OTA 损失)
```

#### 模型缩放

某些模型支持缩放配置（如 YOLOv11）：

```yaml
# yolov11.yaml
model:
  scales:  # 模型缩放常量 [depth, width, max_channels]
    n: [0.50, 0.25, 1024]   # nano: 约 2.6M 参数
    s: [0.50, 0.50, 1024]   # small: 约 9.5M 参数
    m: [0.50, 1.00, 512]    # medium: 约 20M 参数
    l: [1.00, 1.00, 512]    # large: 约 25M 参数
    x: [1.00, 1.50, 512]    # xlarge: 约 57M 参数
  # ... 其他配置

# 使用缩放版本
python train.py --cfg cfg/model/yolov11n.yaml  # 使用 nano 版本
```

---

### 目标检测

#### 数据准备

**数据集格式**

数据集采用 YOLO 格式，目录结构如下：

```
dataset/
├── train/
│   ├── images/          # 或 JPEGImages/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── labels/
│       ├── img1.txt
│       └── img2.txt
├── val/
│   ├── images/
│   └── labels/
└── train.txt           # 训练图片路径列表
    val.txt            # 验证图片路径列表
```

**标签格式**

标签文件为 `.txt` 格式，每行表示一个目标：
```
class_id center_x center_y width height
```

示例：
```
1 0.683 0.611 0.586 0.244  # class_id=1, 中心点(0.683, 0.611), 宽高(0.586, 0.244)
0 0.123 0.456 0.234 0.345  # 归一化坐标
```

**train.txt 和 val.txt 格式**

每行包含图片的绝对路径或相对路径：
```
/home/work/voc/images/train/2007_000005.jpg
/home/work/voc/images/train/2007_000006.jpg
```

**标签路径规则**

标签文件路径基于图片路径自动生成：
- 图片路径：`/path/to/images/train/img.jpg`
- 标签路径：`/path/to/labels/train/img.txt`（将 `images` 替换为 `labels`）

#### 数据配置

创建数据配置文件 `data/your_dataset.yaml`：

```yaml
# your_dataset.yaml
train: VOC2007_YOLO/train.txt  # 训练集路径文件
val: VOC2007_YOLO/val.txt      # 验证集路径文件
test: VOC2007_YOLO/test.txt    # 测试集路径文件（可选）

nc: 20  # 类别数量
names: ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 
        'bus', 'car', 'cat', 'chair', 'cow', 
        'diningtable', 'dog', 'horse', 'motorbike', 'person', 
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
```

#### 训练配置

**基础训练命令**
```bash
python train.py \
  --cfg cfg/model/yolov11.yaml \
  --data data/voc.yaml \
  --batch-size 16 \
  --epochs 300 \
  --img-size 640
```

**进阶训练选项**
```bash
python train.py \
  --cfg cfg/model/yolov11.yaml \
  --data data/voc.yaml \
  --weights yolov11.pt \              # 预训练模型（可选）
  --batch-size 16 \
  --epochs 300 \
  --img-size 640 \
  --hyp data/hyp.yaml \               # 超参数配置
  --device 0 \                        # GPU 设备
  --workers 8 \                       # 数据加载线程数
  --optimizer SGD \                   # 优化器 (SGD/Adam/AdamW)
  --multi-scale \                     # 多尺度训练
  --sync-bn \                         # 同步 BatchNorm（多 GPU）
  --fabric \                          # 混合精度训练加速
  --warm-restart \                    # 热重启训练策略
  --resume                            # 恢复训练
```

#### 测试配置

**基础测试命令**
```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/voc.yaml
```

**完整测试选项**
```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/voc.yaml \
  --batch-size 1 \
  --img-size 640 \
  --conf-thres 0.005 \                # 置信度阈值
  --iou-thres 0.5 \                   # NMS IoU 阈值
  --task val \                        # 任务类型 (train/val/test)
  --augment \                         # 测试时增强
  --save-txt \                        # 保存检测结果到 txt
  --save-json \                       # 保存 COCO 格式 JSON
  --save-conf \                       # 保存置信度分数
  --verbose                           # 详细输出（按类别显示 mAP）
```

#### 推理配置

**单张图片推理**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source path/to/image.jpg
```

**批量图片推理**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source inference/images/
```

**视频推理**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source path/to/video.mp4
```

**摄像头实时推理**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source 0  # 0 为默认摄像头
```

**完整推理选项**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source inference/images/ \
  --img-size 640 \
  --conf-thres 0.5 \                  # 置信度阈值
  --iou-thres 0.5 \                   # NMS IoU 阈值
  --device 0 \                        # GPU 设备
  --view-img \                        # 显示结果
  --save-txt \                        # 保存标签文件
  --save-conf \                       # 保存置信度
  --classes 0 1 2 \                   # 只检测指定类别
  --agnostic-nms \                    # 类别无关 NMS
  --augment                           # 推理时增强
```

---

### 实例分割（YOLOv8-Segment）

#### 数据准备

**数据集格式**

实例分割需要多边形格式的 mask 标注：

```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── val/
│       └── ...
├── labels/
│   ├── train/
│   │   ├── img1.txt  # 多边形格式: class_id x1 y1 x2 y2 ... xn yn
│   │   └── img2.txt
│   └── val/
│       └── ...
└── masks/  # 可选的 mask 文件目录
    ├── train/
    └── val/
```

**标签格式**

标签文件中每行表示一个对象，包含多边形坐标：
```
class_id x1 y1 x2 y2 x3 y3 ... xn yn
```

示例：
```
0 100 200 150 200 150 250 100 250
1 300 400 350 400 350 450 300 450
```

#### 数据配置

创建实例分割数据配置文件 `data/coco-seg.yaml`：

```yaml
# coco-seg.yaml
path: /path/to/your/dataset
train: images/train
val: images/val
nc: 80
names: ['person', 'bicycle', 'car', ...]  # 类别名称
```

#### 训练实例分割模型

```bash
# 训练 YOLOv8n-segment
python train.py \
  --data data/coco-seg.yaml \
  --model yolov8n-segment.yaml \
  --epochs 300 \
  --batch-size 16 \
  --img-size 640

# 训练其他规模
python train.py --data data/coco-seg.yaml --model yolov8s-segment.yaml --epochs 300 --batch-size 16
python train.py --data data/coco-seg.yaml --model yolov8m-segment.yaml --epochs 300 --batch-size 8
python train.py --data data/coco-seg.yaml --model yolov8l-segment.yaml --epochs 300 --batch-size 4
python train.py --data data/coco-seg.yaml --model yolov8x-segment.yaml --epochs 300 --batch-size 2
```

#### 测试实例分割模型

```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/coco-seg.yaml \
  --img-size 640
```

#### 实例分割推理

```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source inference/images/ \
  --img-size 640
```

**模型输出**：
- 训练模式：`(feats, mask_coefficients, proto)`
- 推理模式：`(detections, (feats, mask_coefficients, proto))`
- 最终 mask 生成：`mask = mask_coefficients @ proto`

### 旋转目标检测（YOLOv8-OBB）

#### 数据准备

**数据集格式**

OBB 数据集需要 xywhr 格式的旋转边界框标注：

```
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    │   ├── img1.txt  # 格式: class_id x y w h r
    │   └── img2.txt
    └── val/
```

**标签格式**

每行表示一个旋转对象：
```
class_id center_x center_y width height angle
```

其中：
- `center_x, center_y`: 归一化中心坐标 [0, 1]
- `width, height`: 归一化尺寸 [0, 1]
- `angle`: 旋转角度（弧度）

示例：
```
0 0.5 0.5 0.3 0.2 0.785  # class_id=0, 中心(0.5,0.5), 尺寸(0.3,0.2), 角度=π/4
1 0.2 0.3 0.1 0.15 -0.523  # 角度=-π/6
```

#### 数据配置

创建 OBB 数据配置文件 `data/dota.yaml`：

```yaml
# dota.yaml
path: /path/to/dota/dataset
train: images/train
val: images/val
nc: 15
names: ['plane', 'ship', 'storage-tank', ...]  # DOTA 类别名称
```

#### 训练 OBB 模型

```bash
# 训练 YOLOv8n-obb
python train.py \
  --data data/dota.yaml \
  --model yolov8n-obb.yaml \
  --epochs 300 \
  --batch-size 16 \
  --img-size 640

# 训练其他规模
python train.py --data data/dota.yaml --model yolov8s-obb.yaml --epochs 300 --batch-size 16
python train.py --data data/dota.yaml --model yolov8m-obb.yaml --epochs 300 --batch-size 8
```

#### 测试 OBB 模型

```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/dota.yaml \
  --img-size 640
```

**模型输出**：
- 训练模式：`(feats, angle)`
- 推理模式：`(detections_with_angle, (feats, angle))`
- 输出格式：`[x, y, w, h, angle, conf, cls]`，其中 angle 为弧度

### 语义分割

#### 数据准备

**数据集格式**

使用 Labelme 标注工具创建 JSON 格式的标注，然后转换为 PNG 标签：

```
dataset/
├── Training_Images/     # 训练图片
│   ├── img1.jpg
│   └── img2.jpg
├── Training_Labels/     # 训练标签（PNG 格式，8 位深度）
│   ├── img1.png
│   └── img2.png
├── Test_Images/         # 测试图片
│   └── ...
└── Test_Labels/         # 测试标签
    └── ...
```

**标签转换**

将 Labelme JSON 转换为 PNG 标签：
```bash
python tool/seg_json2png.py --source path/to/json_files --output path/to/labels
```

#### 数据配置

创建分割数据配置文件 `data/seg_dataset.yaml`：

```yaml
# seg_dataset.yaml
data_path: /home/work/data/citywaterCopy  # 数据集根目录
nc: 2  # 类别数量（包含背景）
names: ["background", "water"]  # 类别名称
```

#### 训练分割模型

```bash
python train_seg.py \
  --cfg cfg/model/unet-yk-sdp.yaml \
  --data data/seg_dataset.yaml \
  --batch-size 2 \
  --epochs 300 \
  --weights ''  # 预训练模型（可选）
```

#### 测试分割模型

```bash
python test_seg.py \
  --weights runs/train_seg/exp/weights/best.pt \
  --cfg cfg/model/unet-yk-sdp.yaml \
  --data data/seg_dataset.yaml
```

#### 分割推理

```bash
python detect_seg.py \
  --weights runs/train_seg/exp/weights/best.pt \
  --cfg cfg/model/unet-yk-sdp.yaml \
  --source inference/images/
```

---

### 图像分类

#### 数据准备

**数据集格式**

```
dataset/
├── train/
│   ├── class1/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   ├── class2/
│   │   └── ...
│   └── ...
└── test/
    ├── class1/
    └── class2/
```

#### 训练分类模型

```bash
# 训练 YOLOv8n-cls
python train_cls.py \
  --cfg cfg/model/yolov8n-cls.yaml \
  --data data/dataset_name \
  --epochs 100 \
  --batch-size 16

# 训练其他规模
python train_cls.py --cfg cfg/model/yolov8s-cls.yaml --data data/dataset_name --epochs 100
python train_cls.py --cfg cfg/model/yolov8m-cls.yaml --data data/dataset_name --epochs 100
python train_cls.py --cfg cfg/model/yolov8l-cls.yaml --data data/dataset_name --epochs 100
python train_cls.py --cfg cfg/model/yolov8x-cls.yaml --data data/dataset_name --epochs 100
```

#### 测试分类模型

```bash
python test_cls.py \
  --weights runs/train_cls/exp/weights/best.pt \
  --data data/dataset_name
```

#### 分类推理

```bash
python detect_cls.py \
  --weights runs/train_cls/exp/weights/best.pt \
  --source path/to/image.jpg
```

### 姿态估计模型（即将推出）

姿态估计模型用于关键点检测，将在后续更新中添加。包括：

- **YOLOv8-Pose**：人体姿态估计，支持关键点检测
- **多人姿态估计**：检测和跟踪多个人
- **关键点格式**：支持 COCO 和其他关键点格式

**计划功能**：
- 关键点检测头
- 姿态专用损失函数
- 关键点可视化工具
- 支持各种姿态估计数据集

---

## ⚙️ 参数详解

### 训练参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--weights` | str | `''` | 预训练模型路径（可选，用于迁移学习） |
| `--cfg` | str | `''` | 模型配置文件路径（必需） |
| `--data` | str | `''` | 数据配置文件路径（必需） |
| `--hyp` | str | `data/hyp.yaml` | 超参数配置文件路径 |
| `--epochs` | int | `300` | 训练轮数 |
| `--batch-size` | int | `16` | 批次大小（根据 GPU 内存调整） |
| `--img-size` | int list | `[640, 640]` | 输入图片尺寸 `[height, width]` |
| `--device` | str | `''` | 计算设备（`0` 或 `0,1,2,3` 或 `cpu`） |
| `--workers` | int | `8` | 数据加载线程数 |
| `--optimizer` | str | `SGD` | 优化器选择（`SGD`/`Adam`/`AdamW`） |
| `--project` | str | `runs/train` | 项目保存目录 |
| `--name` | str | `exp` | 实验名称 |
| `--exist-ok` | flag | False | 允许覆盖已存在的实验目录 |
| `--resume` | flag | False | 恢复之前中断的训练 |
| `--clear` | flag | False | 从 epoch 0 重新开始训练（即使加载了模型） |
| `--fabric` | flag | False | 启用混合精度训练加速（使用 Lightning Fabric） |
| `--warm-restart` | flag | False | 启用热重启训练策略（分 4 阶段减少数据增强） |
| `--multi-scale` | flag | False | 多尺度训练（随机缩放 ±50%） |
| `--rect` | flag | False | 矩形训练（减少填充） |
| `--sync-bn` | flag | False | 同步 BatchNorm（多 GPU 训练） |
| `--linear-lr` | flag | False | 线性学习率调度（默认使用余弦调度） |
| `--label-smoothing` | float | `0.0` | 标签平滑系数 |
| `--single-cls` | flag | False | 将多类数据视为单类训练 |
| `--freeze` | int list | `[0]` | 冻结指定层（用于微调） |
| `--image-weights` | flag | False | 使用加权图片选择训练 |
| `--noautoanchor` | flag | False | 禁用自动 anchor 计算 |
| `--novaleach` | flag | False | 每个 epoch 不进行验证 |
| `--notest` | flag | False | 只在最后 epoch 测试 |
| `--notonlybest` | flag | False | 不只保存最佳和最后模型 |
| `--nosave` | flag | False | 只保存最终检查点 |
| `--earlystop` | int | `50` | 早停：最佳模型未更新次数 |
| `--conf-thres` | float | `0.005` | 置信度阈值（训练时过滤低置信度框） |
| `--iou-thres` | float | `0.5` | NMS IoU 阈值 |
| `--save-period` | int | `-1` | 每隔 N 个 epoch 保存模型（-1 表示禁用） |
| `--evolve` | flag | False | 超参数进化 |

### 测试参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--weights` | str | `''` | 模型权重路径（必需） |
| `--data` | str | `''` | 数据配置文件路径（必需） |
| `--batch-size` | int | `1` | 批次大小 |
| `--img-size` | int list | `[640, 640]` | 输入图片尺寸 |
| `--conf-thres` | float | `0.005` | 置信度阈值 |
| `--iou-thres` | float | `0.5` | NMS IoU 阈值 |
| `--task` | str | `val` | 任务类型（`train`/`val`/`test`） |
| `--device` | str | `''` | 计算设备 |
| `--augment` | flag | False | 测试时数据增强 |
| `--verbose` | flag | False | 详细输出（按类别显示 mAP） |
| `--save-txt` | flag | False | 保存检测结果到 `.txt` 文件 |
| `--save-json` | flag | False | 保存 COCO 格式 JSON 结果 |
| `--save-hybrid` | flag | False | 保存标签+预测混合结果 |
| `--save-conf` | flag | False | 在 `.txt` 标签中保存置信度 |
| `--single-cls` | flag | False | 单类模式 |
| `--project` | str | `runs/test` | 结果保存目录 |
| `--name` | str | `exp` | 实验名称 |
| `--exist-ok` | flag | False | 允许覆盖已存在目录 |
| `--excel` | str | `test_result.xlsx` | Excel 结果文件路径 |

### 推理参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--weights` | str list | `''` | 模型权重路径（必需，可多个） |
| `--source` | str | `''` | 输入源（图片/视频/文件夹/摄像头/URL） |
| `--img-size` | int list | `[640, 640]` | 输入图片尺寸 |
| `--conf-thres` | float | `0.5` | 置信度阈值 |
| `--iou-thres` | float | `0.5` | NMS IoU 阈值 |
| `--device` | str | `''` | 计算设备 |
| `--view-img` | flag | False | 显示结果 |
| `--save-txt` | flag | False | 保存结果到 `.txt` 文件 |
| `--save-conf` | flag | False | 保存置信度到 `.txt` 文件 |
| `--nosave` | flag | False | 不保存图片/视频 |
| `--classes` | int list | None | 只检测指定类别（如 `--classes 0 1 2`） |
| `--agnostic-nms` | flag | False | 类别无关 NMS |
| `--augment` | flag | False | 推理时增强 |
| `--trace` | flag | False | 模型追踪（优化推理速度） |
| `--project` | str | `runs/detect` | 结果保存目录 |
| `--name` | str | `exp` | 实验名称 |
| `--exist-ok` | flag | False | 允许覆盖已存在目录 |

**source 参数支持格式**：
- 图片：`path/to/image.jpg`
- 视频：`path/to/video.mp4`
- 文件夹：`path/to/images/`
- 摄像头：`0` 或 `1`（摄像头索引）
- URL：`http://...` 或 `rtsp://...`
- 图片列表：`path/to/list.txt`

### 导出参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--weights` | str | `''` | 模型权重路径（必需） |
| `--img-size` | int list | `[640, 640]` | 导出时的图片尺寸 |
| `--batch-size` | int | `1` | 批次大小 |
| `--device` | str | `cpu` | 导出设备 |
| `--dynamic` | flag | False | 动态 ONNX 轴（动态输入尺寸） |
| `--dynamic-batch` | flag | False | 动态批次大小（用于 TensorRT/ONNX Runtime） |
| `--simplify` | flag | False | 简化 ONNX 模型 |
| `--end2end` | flag | False | 导出端到端 ONNX（包含 NMS） |
| `--include-nms` | flag | False | 包含 NMS 层 |
| `--no-grid` | flag | False | 不导出 Detect 层的 grid |
| `--max-wh` | int | None | NMS 最大宽高（None 用于 TensorRT，整数用于 ONNX Runtime） |
| `--topk-all` | int | `100` | 每张图片保留的 top-k 目标数 |
| `--iou-thres` | float | `0.5` | NMS IoU 阈值 |
| `--conf-thres` | float | `0.25` | NMS 置信度阈值 |
| `--fp16` | flag | False | CoreML FP16 半精度导出 |
| `--int8` | flag | False | CoreML INT8 量化 |

**导出示例**
```bash
# 导出 ONNX
python export.py --weights best.pt --img-size 640

# 导出动态批次 ONNX
python export.py --weights best.pt --dynamic-batch --img-size 640

# 导出端到端 ONNX（包含 NMS）
python export.py --weights best.pt --end2end --img-size 640

# 导出 FP16 ONNX
python export.py --weights best.pt --fp16
```

### 超参数配置

超参数配置文件位于 `data/hyp.yaml`，详细说明如下：

#### 优化器参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `lr0` | `0.01` | 初始学习率（SGD 推荐 1e-2，Adam 推荐 1e-3） |
| `lrf` | `0.1` | 最终学习率因子（`最终学习率 = lr0 * lrf`） |
| `momentum` | `0.937` | SGD 动量 / Adam beta1 |
| `weight_decay` | `0.0005` | 权重衰减（L2 正则化） |
| `warmup_epochs` | `3.0` | 预热轮数（可以是小数） |
| `warmup_momentum` | `0.8` | 预热初始动量 |
| `warmup_bias_lr` | `0.1` | 预热初始偏置学习率 |

#### 损失函数参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `box` | `0.05` | 边界框损失权重 |
| `cls` | `0.3` | 分类损失权重 |
| `cls_pw` | `1.0` | 分类 BCE 损失正样本权重 |
| `obj` | `0.7` | 目标置信度损失权重（随像素缩放） |
| `obj_pw` | `1.0` | 目标 BCE 损失正样本权重 |
| `iou_t` | `0.20` | IoU 训练阈值 |
| `anchor_t` | `4.0` | Anchor 倍数阈值 |
| `fl_gamma` | `0.0` | Focal Loss gamma（0.0 表示不使用 Focal Loss） |

#### 数据增强参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `hsv_h` | `0.015` | HSV 色调增强（± 比例） |
| `hsv_s` | `0.7` | HSV 饱和度增强（± 比例） |
| `hsv_v` | `0.4` | HSV 明度增强（± 比例） |
| `degrees` | `0.0` | 旋转角度（± 度数） |
| `translate` | `0.2` | 平移（± 比例） |
| `scale` | `0.9` | 缩放（± 增益） |
| `shear` | `0.0` | 剪切（± 度数） |
| `perspective` | `0.0` | 透视变换（± 比例，范围 0-0.001） |
| `flipud` | `0.0` | 上下翻转概率 |
| `fliplr` | `0.5` | 左右翻转概率 |
| `mosaic` | `1.0` | Mosaic 增强概率 |
| `mixup` | `0.15` | Mixup 增强概率 |
| `copy_paste` | `0.0` | Copy-Paste 增强概率 |
| `paste_in` | `0.15` | 粘贴增强概率（0 可加速训练） |

#### 训练策略参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `loss_ota` | `1` | 使用 ComputeLossOTA（1=使用，0=不使用） |

**超参数调整建议**：
- **小数据集**：增加 `mosaic`、`mixup` 等增强概率
- **大数据集**：减少增强概率，加快训练速度
- **小目标检测**：增加 `mosaic`、`paste_in` 概率
- **高精度需求**：增加 `box`、`cls` 损失权重
- **快速训练**：设置 `loss_ota=0`、`paste_in=0`

---


## 📁 项目结构

```
QuuDet/
│
├── cfg/                         # ⚙️ 配置文件目录
│   ├── component/              # 组件配置（可自由组合）
│   │   ├── backbone/           # 20+ Backbone 配置
│   │   │   ├── yolov11-backbone.yaml
│   │   │   ├── yolov8-backbone.yaml
│   │   │   ├── yolov7-backbone.yaml
│   │   │   └── ...             # 更多 Backbone 配置
│   │   ├── neck/               # 22+ Neck 配置
│   │   │   ├── yolov11-neck.yaml
│   │   │   ├── fpn-neck.yaml
│   │   │   ├── pafpn-neck.yaml
│   │   │   └── ...             # 更多 Neck 配置
│   │   └── head/               # 12+ Head 配置
│   │       ├── yolo-anchor-free-head.yaml
│   │       ├── yolo-anchor-free-segment-head.yaml  # 实例分割
│   │       ├── yolo-anchor-free-obb-head.yaml      # 旋转检测
│   │       ├── yolov7-head.yaml
│   │       ├── yolov10-detect-head.yaml
│   │       ├── yolov12-detect-head.yaml
│   │       └── ...             # 更多 Head 配置
│   └── model/                  # 完整模型配置
│       ├── yolov11.yaml        # YOLOv11 系列
│       ├── yolov12.yaml        # YOLOv12 系列
│       ├── yolov13.yaml        # YOLOv13 系列
│       ├── yolov8.yaml         # YOLOv8 系列（检测）
│       ├── yolov8-segment.yaml # YOLOv8 实例分割
│       ├── yolov8-obb.yaml     # YOLOv8 旋转检测
│       ├── yolov8-cls.yaml    # YOLOv8 分类
│       ├── yolov7.yaml         # YOLOv7 系列
│       ├── yolov5.yaml         # YOLOv5 系列
│       ├── yolov4.yaml         # YOLOv4 系列
│       ├── yolov3.yaml         # YOLOv3
│       ├── yolov2.yaml         # YOLOv2
│       ├── yolov1.yaml         # YOLOv1
│       ├── unet-yk.yaml        # UNet 语义分割
│       ├── unet-yk-sdp.yaml    # UNet + SDP 模块
│       ├── darknet53-cls.yaml  # DarkNet53 分类
│       └── ...                 # 更多自定义模型
│
├── data/                        # 📊 数据配置和超参数
│   ├── coco.yaml               # COCO 数据集配置
│   ├── voc.yaml                # VOC 数据集配置
│   ├── water.yaml              # 自定义数据集示例
│   ├── hyp.yaml                # 标准超参数配置
│   ├── hyp.tiny.yaml           # 轻量级超参数配置
│   └── scripts/                # 数据处理脚本
│
├── models/                      # 🧠 模型核心代码
│   ├── __init__.py             # 模块初始化
│   ├── yolo.py                 # YOLO 模型主类 (1713 行)
│   ├── common.py               # 通用模块 (Conv, C3, SPPF 等)
│   ├── block.py                # 自定义块定义
│   ├── conv.py                 # 卷积层变体
│   ├── transformer.py          # Transformer 模块
│   ├── experimental.py         # 实验性功能
│   └── util.py                 # 模型工具函数
│
├── utils/                       # 🛠️ 工具函数库
│   ├── __init__.py             # 模块初始化
│   ├── datasets.py             # 数据集加载和增强
│   ├── loss.py                 # 损失函数 (2700+ 行)
│   │                           # - Anchor-based Loss
│   │                           # - SimOTA Loss
│   │                           # - TAL-OTA Loss
│   │                           # - v8SegmentationLoss (实例分割)
│   │                           # - v8OBBLoss (旋转检测)
│   ├── metrics.py              # 评估指标 (mAP, IoU 等)
│   ├── general.py              # 通用工具函数
│   ├── plots.py                # 可视化工具
│   ├── torch_utils.py          # PyTorch 工具函数
│   ├── activations.py          # 激活函数
│   ├── autoanchor.py           # 自动 Anchor 计算
│   ├── add_nms.py              # NMS 添加工具
│   ├── tal.py                  # TAL (Task-Aligned) 工具
│   ├── utils_metrics.py        # 额外评估工具
│   ├── aws/                    # AWS 部署工具
│   │   ├── __init__.py
│   │   ├── resume.py           # 训练恢复
│   │   ├── mime.sh
│   │   └── userdata.sh
│   └── wandb_logging/          # Weights & Biases 日志
│       ├── __init__.py
│       ├── wandb_utils.py
│       └── log_dataset.py
│
├── tool/                        # 🔨 数据转换工具
│   ├── detect_xml2yolo.py      # VOC XML 转 YOLO 格式
│   ├── seg_json2png.py         # Labelme JSON 转 PNG 标签
│   ├── coco_convert_yolo.py    # COCO 转 YOLO 格式
│   └── voc_covert_yolo.py      # VOC 转 YOLO 格式
│
├── runs/                        # 📁 运行结果（自动生成）
│   ├── train/                  # 训练结果
│   │   ├── exp/                # 实验 1
│   │   │   ├── weights/        # 模型权重
│   │   │   │   ├── best.pt     # 最佳模型
│   │   │   │   └── last.pt     # 最后一轮模型
│   │   │   ├── *.yaml          # 配置文件备份
│   │   │   ├── results.txt     # 训练日志
│   │   │   └── *.jpg/*.png     # 训练曲线和样本
│   │   └── exp2/               # 实验 2
│   ├── test/                   # 测试结果
│   │   └── exp/
│   │       ├── *.txt           # 检测结果
│   │       ├── *.jpg/*.png     # 可视化结果
│   │       └── results.xlsx    # Excel 统计表
│   └── detect/                 # 推理结果
│       └── exp/
│           ├── *.jpg/*.png     # 检测结果图片
│           └── labels/         # 标签文件
│
├── logs/                        # 📊 TensorBoard 日志（自动生成）
│   └── [timestamp]/            # 按时间戳组织的日志
│       └── events.out.tfevents.*
│
├── 🎯 目标检测脚本
├── train.py                     # 训练脚本
├── test.py                      # 测试脚本
├── detect.py                    # 推理脚本
├── export.py                    # 模型导出 (ONNX/TensorRT/CoreML)
├── test_onnx.py                 # ONNX 模型测试
│
├── 🖼️ 图像分割脚本
├── train_seg.py                 # 语义分割训练
├── test_seg.py                  # 语义分割测试
├── detect_seg.py                # 语义分割推理
│
├── 🎯 实例分割（YOLOv8-Segment）
│   # 使用 train.py 配合 yolov8-segment.yaml 模型
│   # 自动使用 v8SegmentationLoss
│
├── 🔄 旋转检测（YOLOv8-OBB）
│   # 使用 train.py 配合 yolov8-obb.yaml 模型
│   # 自动使用 v8OBBLoss
│
├── 🏷️ 图像分类脚本
├── train_cls.py                 # 分类训练
├── test_cls.py                  # 分类测试
├── detect_cls.py                # 分类推理
│
├── 📄 项目文档
├── README.md                    # 英文文档
├── README_Zh.md                 # 中文文档
├── requirements.txt             # Python 依赖包
└── LICENSE                      # MIT 许可证
```


---

## 📊 评估指标

### 目标检测指标

- **mAP@0.5**：IoU 阈值 0.5 时的平均精度（均值）
- **mAP@0.5:0.95**：IoU 阈值 0.5 到 0.95（步长 0.05）的平均 mAP
- **Precision**：精确率 = TP / (TP + FP)
- **Recall**：召回率 = TP / (TP + FN)
- **F1-Score**：F1 = 2 * (Precision * Recall) / (Precision + Recall)

### 实例分割指标

- **mAP@0.5**：IoU 阈值 0.5 时的 mask 平均精度
- **mAP@0.5:0.95**：IoU 阈值 0.5 到 0.95 的 mask 平均 mAP
- **Mask IoU**：预测 mask 的交并比

### 旋转检测指标

- **mAP@0.5**：IoU 阈值 0.5 时的旋转框平均精度
- **mAP@0.5:0.95**：IoU 阈值 0.5 到 0.95 的旋转框平均 mAP
- **Rotated IoU**：使用 probiou 计算旋转边界框的 IoU

### 语义分割指标

- **mIoU**：平均交并比（Mean Intersection over Union）
- **Pixel Accuracy**：像素准确率
- **Dice Coefficient**：Dice 系数

### 图像分类指标

- **Top-1 Accuracy**：Top-1 准确率
- **Top-5 Accuracy**：Top-5 准确率

---

## 🔍 常见问题（FAQ）

### Q1: 训练时显存不足怎么办？

**解决方案**：
1. 减小 `--batch-size`（如从 16 降到 8 或 4）
2. 减小 `--img-size`（如从 640 降到 416 或 320）
3. 使用梯度累积（需要修改代码）
4. 使用 `--fabric` 启用混合精度训练

### Q2: 如何选择适合的模型？

**建议**：
- **速度优先**：YOLOv11n, YOLOv8n, YOLOv5s
- **精度优先**：YOLOv11x, YOLOv8x, YOLOv7
- **平衡**：YOLOv11m, YOLOv8m

### Q3: 如何提高小目标检测效果？

**方法**：
1. 使用更大的输入尺寸（`--img-size 1280`）
2. 增加 Mosaic 和 Mixup 增强概率
3. 使用多尺度训练（`--multi-scale`）
4. 调整 anchor（如果使用 anchor-based 模型）
5. 使用更高的分辨率 Backbone

### Q4: 训练过程中 loss 不下降怎么办？

**排查步骤**：
1. 检查数据标注是否正确
2. 降低学习率（修改 `hyp.yaml` 中的 `lr0`）
3. 增加训练轮数
4. 检查数据增强是否过于激进
5. 使用预训练模型初始化

### Q5: 如何导出 ONNX 模型用于部署？

```bash
# 基础导出
python export.py --weights best.pt --img-size 640

# 动态批次（TensorRT/ONNX Runtime）
python export.py --weights best.pt --dynamic-batch --img-size 640

# 端到端导出（包含 NMS）
python export.py --weights best.pt --end2end --img-size 640
```

### Q6: 支持哪些数据格式？

**目标检测**：YOLO 格式（txt 标签：`class_id x y w h`）
**实例分割**：多边形格式（txt 标签：`class_id x1 y1 x2 y2 ... xn yn`）
**旋转检测（OBB）**：旋转框格式（txt 标签：`class_id x y w h angle`）
**语义分割**：PNG 标签（8 位深度）
**分类**：文件夹结构（每个类别一个文件夹）



## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

## 🙏 致谢

本项目参考了以下优秀的开源项目：

<details><summary> <b>展开查看</b> </summary>

- [Darknet](https://github.com/AlexeyAB/darknet)
- [YOLOv7](https://github.com/WongKinYiu/yolov7)
- [YOLOv5](https://github.com/ultralytics/yolov5)
- [YOLOv8](https://github.com/ultralytics/yolov8)
- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)
- [Slim-neck by GSConv](https://github.com/AlanLi1997/Slim-neck-by-GSConv)

</details>

---

## 📚 参考文献

<details><summary> <b>展开查看</b> </summary>

1. Redmon, J., et al. "You only look once: Unified, real-time object detection." CVPR 2016.
2. Redmon, J., & Farhadi, A. "YOLO9000: better, faster, stronger." CVPR 2017.
3. Redmon, J., & Farhadi, A. "Yolov3: An incremental improvement." arXiv 2018.
4. Bochkovskiy, A., et al. "Yolov4: Optimal speed and accuracy of object detection." arXiv 2020.
5. Li, C., et al. "YOLOv6: A single-stage object detection framework for industrial applications." arXiv 2022.
6. Wang, C. Y., et al. "YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors." CVPR 2023.
7. Li, H., et al. "Slim-neck by GSConv: A better design paradigm of detector architectures for autonomous vehicles." arXiv 2022.

更多参考文献请查看 [README.md](README.md) 文件。

</details>

---

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 [Issue](https://github.com/your-repo/QuuDet/issues)
- 发送邮件至：your-email@example.com

---

<div align="center">

**如果这个项目对你有帮助，请给个 ⭐ Star！**

Made with ❤️ by QuuDet Team

</div>
