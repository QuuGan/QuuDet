# QuuDet - Unified Object Detection Framework

<div align="center">

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.7%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7%2B-orange.svg)](https://pytorch.org/)

**A powerful YOLO series object detection framework with flexible component composition and customization**

[English](README.md) | [中文](README_Zh.md)

</div>

---

## 📋 Table of Contents

- [Project Introduction](#project-introduction)
- [Core Features](#core-features)
- [Supported Models](#supported-models)
- [Environment Setup](#environment-setup)
- [Quick Start](#quick-start)
- [Detailed Usage Guide](#detailed-usage-guide)
  - [Network Configuration](#network-configuration)
  - [Object Detection](#object-detection)
  - [Instance Segmentation](#instance-segmentation-yolov8-segment)
  - [Oriented Object Detection (OBB)](#oriented-object-detection-yolov8-obb)
  - [Semantic Segmentation](#semantic-segmentation)
  - [Image Classification](#image-classification)
  - [Pose Estimation](#pose-estimation-models-coming-soon)
- [Parameter Reference](#parameter-reference)
  - [Training Parameters](#training-parameters)
  - [Testing Parameters](#testing-parameters)
  - [Inference Parameters](#inference-parameters)
  - [Export Parameters](#export-parameters)
  - [Hyperparameter Configuration](#hyperparameter-configuration)
- [Custom Modules](#custom-modules)
- [Project Structure](#project-structure)
- [Reference Resources](#reference-resources)

---

## 📖 Project Introduction

**QuuDet** is a unified object detection framework based on PyTorch, designed to provide researchers and developers with a flexible and easy-to-use platform for building YOLO series models. The core advantages of this framework are:

1. **Full YOLO Series Support** - Supports all versions from YOLOv1 to YOLOv13
2. **Component-based Design** - Backbone, Neck, and Head components can be freely split and combined
3. **Multi-task Support** - Simultaneously supports:
   - **Object Detection**: Standard bounding box detection
   - **Image Classification**: Image-level classification
4. **Highly Customizable** - Easily build custom model architectures through YAML configuration files
5. **Production Ready** - Comprehensive loss functions, training strategies, and export capabilities

---

## ✨ Core Features

- ✅ **Complete YOLO Series Support**: YOLOv1, YOLOv2, YOLOv3, YOLOv4, YOLOv5, YOLOv6, YOLOv7, YOLOv8, YOLOv9, YOLOv10, YOLOv11, YOLOv12, YOLOv13
- ✅ **Flexible Component System**: Backbone, Neck, Head can be independently configured and replaced
- ✅ **Multi-task Capabilities**: 
  - **Object Detection**: Standard bounding box detection
  - **Image Classification**: YOLOv12-CLS, YOLOv11-CLS and DarkNet53-CLS, etc.
- ✅ **Advanced Loss Functions**: Supports Anchor-based, SimOTA, TAL-OTA, v8SegmentationLoss, v8OBBLoss and other loss functions
- ✅ **Rich Training Strategies**: Warm Restart, Mixed Precision Training (Fabric), EMA, etc.
- ✅ **Comprehensive Export Functions**: Supports ONNX, TensorRT, CoreML and other format exports
---

## 🎯 Supported Models

### Object Detection Models

#### Classic YOLO Series

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv1 | `cfg/model/yolov1.yaml` | First YOLO version |
| YOLOv2 | `cfg/model/yolov2.yaml` | Anchor-based detection |
| YOLOv3 | `cfg/model/yolov3.yaml` | Multi-scale detection |

#### YOLOv4 Series

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv4 | `cfg/model/yolov4.yaml` | CSP architecture |
| YOLOv4-Tiny | `cfg/model/yolov4-tiny.yaml` | Lightweight version |
| YOLOv4-Tiny-3L | `cfg/model/yolov4-tiny-3l.yaml` | 3-layer tiny version |
| YOLOv4-Tiny-3L-Slim | `cfg/model/yolov4-tiny-3l-slim.yaml` | Slim 3-layer version |
| YOLOv4-Tiny-4L-Slim | `cfg/model/yolov4-tiny-4l-slim.yaml` | Slim 4-layer version |

#### Modern YOLO Series

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv5 | `cfg/model/yolov5.yaml` | Anchor-free detection |
| YOLOv6 | `cfg/model/yolov6.yaml` | Industry-optimized |
| YOLOv7 | `cfg/model/yolov7.yaml` | Trainable bag-of-freebies |
| YOLOv7-Tiny | `cfg/model/yolov7-tiny.yaml` | Lightweight version |
| YOLOv8 | `cfg/model/yolov8.yaml` | Latest architecture (supports n/s/m/l/x scales) |

#### YOLOv9 Series

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv9t | `cfg/model/yolov9t.yaml` | Tiny version |
| YOLOv9s | `cfg/model/yolov9s.yaml` | Small version |
| YOLOv9m | `cfg/model/yolov9m.yaml` | Medium version |
| YOLOv9c | `cfg/model/yolov9c.yaml` | C version |

#### YOLOv10 Series

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv10n | `cfg/model/yolov10n.yaml` | Nano version |
| YOLOv10s | `cfg/model/yolov10s.yaml` | Small version |
| YOLOv10m | `cfg/model/yolov10m.yaml` | Medium version |
| YOLOv10l | `cfg/model/yolov10l.yaml` | Large version |
| YOLOv10x | `cfg/model/yolov10x.yaml` | XLarge version |

#### YOLOv11 Series

| Model | Config File                              | Description                              |
|-------|------------------------------------------|------------------------------------------|
| YOLOv11 | `cfg/model/yolov11.yaml`                 | Base version (supports n/s/m/l/x scales) |
| YOLOv11-Efficient | `cfg/model/yolov11-efficient.yaml`       | Efficient variant                        |

#### YOLOv12 Series

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv12 | `cfg/model/yolov12.yaml` | Base version (supports n/s/m/l/x scales) |
| YOLOv12-Efficient | `cfg/model/yolov12-efficient.yaml` | Efficient variant |
| YOLOv12-Official | `cfg/model/yolov12-official.yaml` | Official implementation |

#### YOLOv13 Series

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv13 | `cfg/model/yolov13.yaml` | Base version (supports n/s/m/l/x scales) |
| YOLOv13-Efficient | `cfg/model/yolov13-efficient.yaml` | Efficient variant |

---

#### Complete Object Detection Models List

The following table lists all object detection model series available in this project:

| Series | Config Files | Variants | Scales | Description |
|--------|-------------|---|--------|-------------|
| **YOLOv1** | `yolov1.yaml` | 1 | - | First YOLO version |
| **YOLOv2** | `yolov2.yaml` | 1 | - | Anchor-based detection |
| **YOLOv3** | `yolov3.yaml` | 1 | - | Multi-scale detection |
| **YOLOv4** | `yolov4.yaml`, `yolov4-tiny.yaml`, `yolov4-tiny-3l.yaml`, `yolov4-tiny-3l-slim.yaml`, `yolov4-tiny-4l-slim.yaml` | 5 | - | CSP architecture with lightweight variants |
| **YOLOv5** | `yolov5.yaml` | 1 | - | Anchor-free detection |
| **YOLOv6** | `yolov6.yaml` | 1 | - | Industry-optimized |
| **YOLOv7** | `yolov7.yaml`, `yolov7-tiny.yaml` | 2 | - | Trainable bag-of-freebies |
| **YOLOv8** | `yolov8.yaml` | 1 | n/s/m/l/x | Latest architecture |
| **YOLOv9** | `yolov9t.yaml`, `yolov9s.yaml`, `yolov9m.yaml`, `yolov9c.yaml` | 4 | - | Multiple scale variants |
| **YOLOv10** | `yolov10n.yaml`, `yolov10s.yaml`, `yolov10m.yaml`, `yolov10l.yaml`, `yolov10x.yaml` | 5 | - | End-to-end optimized |
| **YOLOv11** | `yolov11.yaml`, `yolov11-efficient.yaml`| 2 | n/s/m/l/x | Base + Efficient|
| **YOLOv12** | `yolov12.yaml`, `yolov12-efficient.yaml`, `yolov12-official.yaml` | 3 | n/s/m/l/x | Base + Efficient + Official variants |
| **YOLOv13** | `yolov13.yaml`, `yolov13-efficient.yaml` | 2 | n/s/m/l/x | Base + Efficient variants |

**Total**: 13 YOLO series with 35+ model configurations

**Note**: 
- Models with scale support (n/s/m/l/x) can generate 5 scale variants (nano, small, medium, large, xlarge) from a single config file
- Scale variants are automatically generated: use `--cfg cfg/model/yolov11n.yaml` to specify a scale
- Each series may have multiple variants (efficient, EPGO, WT, etc.) as separate config files

---

### Instance Segmentation Models

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv8-Segment | `cfg/model/yolov8-segment.yaml` | Instance segmentation with mask prediction (supports n/s/m/l/x scales) |

**Features**:
- Mask prediction with Proto module
- Support for overlapping masks
- v8SegmentationLoss for training
- All scales (n/s/m/l/x) available through model scaling

**Usage**:
```bash
# Train with different scales
python train.py --model yolov8-segment.yaml --data data.yaml  # Default or specify scale
```

### Oriented Object Detection (OBB) Models

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv8-OBB | `cfg/model/yolov8-obb.yaml` | Rotated bounding box detection (supports n/s/m/l/x scales) |

**Features**:
- Rotation angle prediction ([-π/4, 3π/4])
- Rotated bounding box format (xywhr)
- v8OBBLoss with probiou for rotated box IoU
- RotatedTaskAlignedAssigner for task-aligned assignment
- All scales (n/s/m/l/x) available through model scaling

**Usage**:
```bash
# Train with different scales
python train.py --model yolov8-obb.yaml --data data.yaml  # Default or specify scale
```

### Semantic Segmentation Models

- UNet-YK (`cfg/model/unet-yk.yaml`)
- UNet-YK-SDP (`cfg/model/unet-yk-sdp.yaml`)

### Classification Models

| Model | Config File | Description |
|-------|-------------|-------------|
| YOLOv8-CLS | `cfg/model/yolov8-cls.yaml` | YOLOv8 classification (supports n/s/m/l/x scales) |
| YOLOv11-CLS | `cfg/model/yolov11-cls.yaml` | YOLOv11 classification |
| YOLOv12-CLS | `cfg/model/yolov12-cls.yaml` | YOLOv12 classification |
| DarkNet53-CLS | `cfg/model/darknet53-cls.yaml` | DarkNet53 classification backbone |

### Pose Estimation Models (Coming Soon)

- YOLOv8-Pose: Keypoint detection model
- Support for human pose estimation
- Multi-person keypoint detection

---

### Model Selection Guide

**For Object Detection:**
- **Speed Priority**: YOLOv4-Tiny, YOLOv7-Tiny, YOLOv9t, YOLOv10n, YOLOv11n
- **Accuracy Priority**: YOLOv8x, YOLOv10x, YOLOv11x, YOLOv12x, YOLOv13x
- **Balanced**: YOLOv8m, YOLOv10m, YOLOv11m, YOLOv12m

**For Instance Segmentation:**
- Use `yolov8-segment.yaml` with scale parameter (n/s/m/l/x)

**For Oriented Detection:**
- Use `yolov8-obb.yaml` with scale parameter (n/s/m/l/x)

**For Classification:**
- **Lightweight**: YOLOv8n-cls, YOLOv11-cls
- **High Accuracy**: YOLOv8x-cls, DarkNet53-CLS

**Note**: Models with scale support (n/s/m/l/x) can be specified in the config file or through command line arguments.

---

## 🚀 Environment Setup

### System Requirements

- Python 3.7+
- PyTorch 1.7.0+
- CUDA 10.2+ (Recommended for GPU training)
- Ubuntu 18.04+ / Windows 10+ / macOS 10.15+

### Installation Steps

1. **Clone Repository**
```bash
git clone https://github.com/your-repo/QuuDet.git
cd QuuDet
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt 
```

3. **Verify Installation**
```bash
python -c "import torch; print(torch.__version__)"
```

### Dependency Packages

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >=1.7.0, !=1.12.0 | Deep learning framework |
| torchvision | >=0.8.1, !=0.13.0 | Vision utilities |
| opencv-python | >=4.1.1 | Image processing |
| numpy | >=1.18.5, <1.24.0 | Numerical computing |
| PyYAML | >=5.3.1 | Config file parsing |
| matplotlib | >=3.2.2 | Visualization |
| tensorboard | >=2.4.1 | Training monitoring |

---

## 🎬 Quick Start

### Quick Reference Table

| Task | Model Config | Training Command | Loss Function |
|------|-------------|------------------|---------------|
| **Object Detection** | `yolov8n.yaml` | `python train.py --model yolov8n.yaml --data data.yaml` | `TalOTA-anchor-free-loss` |
| **Instance Segmentation** | `yolov8n-segment.yaml` | `python train.py --model yolov8n-segment.yaml --data data.yaml` | `v8SegmentationLoss` |
| **Oriented Detection (OBB)** | `yolov8n-obb.yaml` | `python train.py --model yolov8n-obb.yaml --data data.yaml` | `v8OBBLoss` |
| **Image Classification** | `yolov8n-cls.yaml` | `python train_cls.py --cfg yolov8n-cls.yaml --data data/` | Classification Loss |
| **Semantic Segmentation** | `unet-yk-sdp.yaml` | `python train_seg.py --cfg unet-yk-sdp.yaml --data data.yaml` | Segmentation Loss |

### Object Detection Example

**Training Model**
```bash
python train.py --cfg cfg/model/yolov11.yaml --data data/voc.yaml --batch-size 16 --epochs 300
```

**Testing Model**
```bash
python test.py --weights runs/train/exp/weights/best.pt --data data/voc.yaml
```

**Inference**
```bash
python detect.py --weights runs/train/exp/weights/best.pt --source inference/images
```

### Instance Segmentation Example

**Training YOLOv8-Segment**
```bash
python train.py --model yolov8n-segment.yaml --data data/coco-seg.yaml --batch-size 16 --epochs 300
```

### Oriented Detection Example

**Training YOLOv8-OBB**
```bash
python train.py --model yolov8n-obb.yaml --data data/dota.yaml --batch-size 16 --epochs 300
```

---

## 📚 Detailed Usage Guide

### Network Configuration

#### Component Configuration

Component configuration files are located in the `cfg/component/` directory, divided into three categories:
- **Backbone** (`cfg/component/backbone/`) - Feature extraction network
- **Neck** (`cfg/component/neck/`) - Feature fusion network
- **Head** (`cfg/component/head/`) - Detection/Segmentation/Classification head

##### Backbone Configuration Example

```yaml
# yolov7-tiny-backbone.yaml
out_layer: [14, 21, 28]  # Output layer indices
activate_function: nn.LeakyReLU(0.1)  # Default activation function

backbone:
  # [from, number, module, args]
  # from: Input layer index, -1 means previous layer, -2 means layer before previous
  # number: Number of module repetitions
  # module: Module name (defined in models/common.py)
  # args: Module parameters (input channel number can be omitted, auto-calculated)
  [[-1, 1, Conv, [32, 3, 2]],   # 0-P1/2: 32 channels, 3x3 conv, stride 2
   [-1, 1, Conv, [64, 3, 2]],   # 1-P2/4: 64 channels, 3x3 conv, stride 2
   [-1, 1, Conv, [32, 1, 1]],   # 2: 32 channels, 1x1 conv
   [-2, 1, Conv, [32, 1, 1]],   # 3: Use layer before previous
   [-1, 1, Conv, [32, 3, 1]],   # 4: 3x3 conv
   [-1, 1, Conv, [32, 3, 1]],   # 5: 3x3 conv
   [[-1, -2, -3, -4], 1, Concat, [1]],  # 6: Concatenate layers 2-5 outputs
   # ... more layers
  ]
```

##### Neck Configuration Example

```yaml
# yolov7-tiny-neck.yaml
out_layer: [29, 38, 47]  # Output layer indices
activate_function: nn.LeakyReLU(0.1)

neck:
  # Use 'in' to specify where to receive input from backbone
  # 'in' values correspond to backbone outputs in reverse order
  [[in, 1, Conv, [256, 1, 1]],   # 0: Receive last backbone output layer
   [-2, 1, Conv, [256, 1, 1]],
   [-1, 1, SP, [5]],              # SP: Spatial Pyramid Pooling
   [-2, 1, SP, [9]],
   [-3, 1, SP, [13]],
   [[-1, -2, -3, -4], 1, Concat, [1]],
   [-1, 1, Conv, [256, 1, 1]],
   [[-1, -7], 1, Concat, [1]],
   [-1, 1, Conv, [256, 1, 1]],   # 8
   [-1, 1, Conv, [128, 1, 1]],
   [-1, 1, nn.Upsample, [None, 2, 'nearest']],  # Upsampling
   [in, 1, Conv, [128, 1, 1]],   # 11: Receive second backbone output layer
   [[-1, -2], 1, Concat, [1]],
   # ... more layers
  ]
```

##### Head Configuration Example

```yaml
# yolo-anchor-free-head.yaml (Anchor-free detection head)
head:
  [
    [[in], 1, V11Detect, [nc]]  # V11Detect: Anchor-free detection head
  ]

# yolov7-head.yaml (Anchor-based detection head)
anchors:
  - [10,13, 16,30, 33,23]   # P3/8 layer anchors
  - [30,61, 62,45, 59,119]  # P4/16 layer anchors
  - [116,90, 156,198, 373,326]  # P5/32 layer anchors

head:
  [
    [[in], 1, IDetect, [nc, anchors]]  # IDetect: Anchor-based detection head
  ]
```

#### Model Configuration

Model configuration files are located in the `cfg/model/` directory, building complete models by combining different components:

```yaml
# yolov7-tiny.yaml
model:
  backbone:
    name: yolov7-tiny-backbone  # Component name
    out_layer: [14, 21, 28]     # Can override component default output layers
    activate_function: nn.LeakyReLU(0.1)  # Can override default activation function
  neck:
    name: yolov7-tiny-neck
    out_layer: [29, 38, 47]
    activate_function: nn.LeakyReLU(0.1)
  head:
    name: yolov7-head
    anchors:  # Can override component default anchors
      - [19,27, 44,40, 38,94]
      - [96,68, 86,152, 180,137]
      - [140,301, 303,264, 238,542]

# Loss function configuration
loss_function: SimOTA-anchor-loss  # Options:
                                   # - anchor-loss (Anchor-based basic loss)
                                   # - SimOTA-anchor-loss (Anchor-based SimOTA loss)
                                   # - TalOTA-anchor-free-loss (Anchor-free TAL-OTA loss)
```

#### Model Scaling

Some models support scaling configuration (e.g., YOLOv11):

```yaml
# yolov11.yaml
model:
  scales:  # Model scaling constants [depth, width, max_channels]
    n: [0.50, 0.25, 1024]   # nano: ~2.6M parameters
    s: [0.50, 0.50, 1024]   # small: ~9.5M parameters
    m: [0.50, 1.00, 512]    # medium: ~20M parameters
    l: [1.00, 1.00, 512]    # large: ~25M parameters
    x: [1.00, 1.50, 512]    # xlarge: ~57M parameters
  # ... other configurations

# Using scaled versions
python train.py --cfg cfg/model/yolov11n.yaml  # Use nano version
```

---

### Object Detection

#### Data Preparation

**Dataset Format**

Datasets use YOLO format with the following directory structure:

```
dataset/
├── train/
│   ├── images/          # or JPEGImages/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── labels/
│       ├── img1.txt
│       └── img2.txt
├── val/
│   ├── images/
│   └── labels/
└── train.txt           # Training image path list
    val.txt            # Validation image path list
```

**Label Format**

Label files are in `.txt` format, each line represents one object:
```
class_id center_x center_y width height
```

Example:
```
1 0.683 0.611 0.586 0.244  # class_id=1, center(0.683, 0.611), size(0.586, 0.244)
0 0.123 0.456 0.234 0.345  # Normalized coordinates
```

**train.txt and val.txt Format**

Each line contains the absolute or relative path to an image:
```
/home/work/voc/images/train/2007_000005.jpg
/home/work/voc/images/train/2007_000006.jpg
```

**Label Path Rules**

Label file paths are automatically generated based on image paths:
- Image path: `/path/to/images/train/img.jpg`
- Label path: `/path/to/labels/train/img.txt` (replace `images` with `labels`)

#### Data Configuration

Create a data configuration file `data/your_dataset.yaml`:

```yaml
# your_dataset.yaml
train: VOC2007_YOLO/train.txt  # Training set path file
val: VOC2007_YOLO/val.txt      # Validation set path file
test: VOC2007_YOLO/test.txt    # Test set path file (optional)

nc: 20  # Number of classes
names: ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 
        'bus', 'car', 'cat', 'chair', 'cow', 
        'diningtable', 'dog', 'horse', 'motorbike', 'person', 
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
```

#### Training Configuration

**Basic Training Command**
```bash
python train.py \
  --cfg cfg/model/yolov11.yaml \
  --data data/voc.yaml \
  --batch-size 16 \
  --epochs 300 \
  --img-size 640
```

**Advanced Training Options**
```bash
python train.py \
  --cfg cfg/model/yolov11.yaml \
  --data data/voc.yaml \
  --weights yolov11.pt \              # Pre-trained model (optional)
  --batch-size 16 \
  --epochs 300 \
  --img-size 640 \
  --hyp data/hyp.yaml \               # Hyperparameter configuration
  --device 0 \                        # GPU device
  --workers 8 \                       # Data loading threads
  --optimizer SGD \                   # Optimizer (SGD/Adam/AdamW)
  --multi-scale \                     # Multi-scale training
  --sync-bn \                         # Sync BatchNorm (multi-GPU)
  --fabric \                          # Mixed precision training acceleration
  --warm-restart \                    # Warm restart training strategy
  --resume                            # Resume training
```

#### Testing Configuration

**Basic Testing Command**
```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/voc.yaml
```

**Complete Testing Options**
```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/voc.yaml \
  --batch-size 1 \
  --img-size 640 \
  --conf-thres 0.005 \                # Confidence threshold
  --iou-thres 0.5 \                   # NMS IoU threshold
  --task val \                        # Task type (train/val/test)
  --augment \                         # Test-time augmentation
  --save-txt \                        # Save detection results to txt
  --save-json \                       # Save COCO format JSON
  --save-conf \                       # Save confidence scores
  --verbose                           # Verbose output (show mAP by class)
```

#### Inference Configuration

**Single Image Inference**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source path/to/image.jpg
```

**Batch Image Inference**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source inference/images/
```

**Video Inference**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source path/to/video.mp4
```

**Camera Real-time Inference**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source 0  # 0 is default camera
```

**Complete Inference Options**
```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source inference/images/ \
  --img-size 640 \
  --conf-thres 0.5 \                  # Confidence threshold
  --iou-thres 0.5 \                   # NMS IoU threshold
  --device 0 \                        # GPU device
  --view-img \                        # Display results
  --save-txt \                        # Save label files
  --save-conf \                       # Save confidence
  --classes 0 1 2 \                   # Only detect specified classes
  --agnostic-nms \                    # Class-agnostic NMS
  --augment                           # Inference-time augmentation
```

---

### Instance Segmentation (YOLOv8-Segment)

#### Data Preparation

**Dataset Format**

Instance segmentation requires mask annotations in polygon format:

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
│   │   ├── img1.txt  # Polygon format: class_id x1 y1 x2 y2 ... xn yn
│   │   └── img2.txt
│   └── val/
│       └── ...
└── masks/  # Optional: mask files directory
    ├── train/
    └── val/
```

**Label Format**

Each line in label file represents one object with polygon coordinates:
```
class_id x1 y1 x2 y2 x3 y3 ... xn yn
```

Example:
```
0 100 200 150 200 150 250 100 250
1 300 400 350 400 350 450 300 450
```

#### Data Configuration

Create instance segmentation data configuration file `data/coco-seg.yaml`:

```yaml
# coco-seg.yaml
path: /path/to/your/dataset
train: images/train
val: images/val
nc: 80
names: ['person', 'bicycle', 'car', ...]  # Class names
```

#### Training Instance Segmentation Model

```bash
# Train YOLOv8n-segment
python train.py \
  --data data/coco-seg.yaml \
  --model yolov8n-segment.yaml \
  --epochs 300 \
  --batch-size 16 \
  --img-size 640

# Train other scales
python train.py --data data/coco-seg.yaml --model yolov8s-segment.yaml --epochs 300 --batch-size 16
python train.py --data data/coco-seg.yaml --model yolov8m-segment.yaml --epochs 300 --batch-size 8
python train.py --data data/coco-seg.yaml --model yolov8l-segment.yaml --epochs 300 --batch-size 4
python train.py --data data/coco-seg.yaml --model yolov8x-segment.yaml --epochs 300 --batch-size 2
```

#### Testing Instance Segmentation Model

```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/coco-seg.yaml \
  --img-size 640
```

#### Instance Segmentation Inference

```bash
python detect.py \
  --weights runs/train/exp/weights/best.pt \
  --source inference/images/ \
  --img-size 640
```

**Model Output**:
- Training: `(feats, mask_coefficients, proto)`
- Inference: `(detections, (feats, mask_coefficients, proto))`
- Final masks are generated by: `mask = mask_coefficients @ proto`

### Oriented Object Detection (YOLOv8-OBB)

#### Data Preparation

**Dataset Format**

OBB datasets require rotated bounding box annotations in xywhr format:

```
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    │   ├── img1.txt  # Format: class_id x y w h r
    │   └── img2.txt
    └── val/
```

**Label Format**

Each line represents one rotated object:
```
class_id center_x center_y width height angle
```

Where:
- `center_x, center_y`: Normalized center coordinates [0, 1]
- `width, height`: Normalized dimensions [0, 1]
- `angle`: Rotation angle in radians

Example:
```
0 0.5 0.5 0.3 0.2 0.785  # class_id=0, center(0.5,0.5), size(0.3,0.2), angle=π/4
1 0.2 0.3 0.1 0.15 -0.523  # angle=-π/6
```

#### Data Configuration

Create OBB data configuration file `data/dota.yaml`:

```yaml
# dota.yaml
path: /path/to/dota/dataset
train: images/train
val: images/val
nc: 15
names: ['plane', 'ship', 'storage-tank', ...]  # DOTA class names
```

#### Training OBB Model

```bash
# Train YOLOv8n-obb
python train.py \
  --data data/dota.yaml \
  --model yolov8n-obb.yaml \
  --epochs 300 \
  --batch-size 16 \
  --img-size 640

# Train other scales
python train.py --data data/dota.yaml --model yolov8s-obb.yaml --epochs 300 --batch-size 16
python train.py --data data/dota.yaml --model yolov8m-obb.yaml --epochs 300 --batch-size 8
```

#### Testing OBB Model

```bash
python test.py \
  --weights runs/train/exp/weights/best.pt \
  --data data/dota.yaml \
  --img-size 640
```

**Model Output**:
- Training: `(feats, angle)`
- Inference: `(detections_with_angle, (feats, angle))`
- Output format: `[x, y, w, h, angle, conf, cls]` where angle is in radians

### Semantic Segmentation

#### Data Preparation

**Dataset Format**

Use Labelme annotation tool to create JSON format annotations, then convert to PNG labels:

```
dataset/
├── Training_Images/     # Training images
│   ├── img1.jpg
│   └── img2.jpg
├── Training_Labels/     # Training labels (PNG format, 8-bit depth)
│   ├── img1.png
│   └── img2.png
├── Test_Images/         # Test images
│   └── ...
└── Test_Labels/         # Test labels
    └── ...
```

**Label Conversion**

Convert Labelme JSON to PNG labels:
```bash
python tool/seg_json2png.py --source path/to/json_files --output path/to/labels
```

#### Data Configuration

Create segmentation data configuration file `data/seg_dataset.yaml`:

```yaml
# seg_dataset.yaml
data_path: /home/work/data/citywaterCopy  # Dataset root directory
nc: 2  # Number of classes (including background)
names: ["background", "water"]  # Class names
```

#### Training Segmentation Model

```bash
python train_seg.py \
  --cfg cfg/model/unet-yk-sdp.yaml \
  --data data/seg_dataset.yaml \
  --batch-size 2 \
  --epochs 300 \
  --weights ''  # Pre-trained model (optional)
```

#### Testing Segmentation Model

```bash
python test_seg.py \
  --weights runs/train_seg/exp/weights/best.pt \
  --cfg cfg/model/unet-yk-sdp.yaml \
  --data data/seg_dataset.yaml
```

#### Segmentation Inference

```bash
python detect_seg.py \
  --weights runs/train_seg/exp/weights/best.pt \
  --cfg cfg/model/unet-yk-sdp.yaml \
  --source inference/images/
```

---

### Image Classification

#### Data Preparation

**Dataset Format**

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

#### Training Classification Model

```bash
# Train YOLOv8n-cls
python train_cls.py \
  --cfg cfg/model/yolov8n-cls.yaml \
  --data data/dataset_name \
  --epochs 100 \
  --batch-size 16

# Train other scales
python train_cls.py --cfg cfg/model/yolov8s-cls.yaml --data data/dataset_name --epochs 100
python train_cls.py --cfg cfg/model/yolov8m-cls.yaml --data data/dataset_name --epochs 100
python train_cls.py --cfg cfg/model/yolov8l-cls.yaml --data data/dataset_name --epochs 100
python train_cls.py --cfg cfg/model/yolov8x-cls.yaml --data data/dataset_name --epochs 100
```

#### Testing Classification Model

```bash
python test_cls.py \
  --weights runs/train_cls/exp/weights/best.pt \
  --data data/dataset_name
```

#### Classification Inference

```bash
python detect_cls.py \
  --weights runs/train_cls/exp/weights/best.pt \
  --source path/to/image.jpg
```

### Pose Estimation Models (Coming Soon)

Pose estimation models for keypoint detection will be added in future updates. This will include:

- **YOLOv8-Pose**: Human pose estimation with keypoint detection
- **Multi-person pose estimation**: Detect and track multiple people
- **Keypoint format**: Support for COCO and other keypoint formats

**Planned Features**:
- Keypoint detection head
- Pose-specific loss functions
- Keypoint visualization tools
- Support for various pose estimation datasets

---

## ⚙️ Parameter Reference

### Training Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--weights` | str | `''` | Path to pre-trained model (optional, for transfer learning) |
| `--cfg` | str | `''` | Model configuration file path (required) |
| `--data` | str | `''` | Data configuration file path (required) |
| `--hyp` | str | `data/hyp.yaml` | Hyperparameter configuration file path |
| `--epochs` | int | `300` | Number of training epochs |
| `--batch-size` | int | `16` | Batch size (adjust according to GPU memory) |
| `--img-size` | int list | `[640, 640]` | Input image size `[height, width]` |
| `--device` | str | `''` | Computing device (`0` or `0,1,2,3` or `cpu`) |
| `--workers` | int | `8` | Number of data loading threads |
| `--optimizer` | str | `SGD` | Optimizer choice (`SGD`/`Adam`/`AdamW`) |
| `--project` | str | `runs/train` | Project save directory |
| `--name` | str | `exp` | Experiment name |
| `--exist-ok` | flag | False | Allow overwriting existing experiment directory |
| `--resume` | flag | False | Resume previously interrupted training |
| `--clear` | flag | False | Start training from epoch 0 (even if model is loaded) |
| `--fabric` | flag | False | Enable mixed precision training acceleration (using Lightning Fabric) |
| `--warm-restart` | flag | False | Enable warm restart training strategy (4 stages, reduce augmentation) |
| `--multi-scale` | flag | False | Multi-scale training (random scale ±50%) |
| `--rect` | flag | False | Rectangular training (reduce padding) |
| `--sync-bn` | flag | False | Sync BatchNorm (multi-GPU training) |
| `--linear-lr` | flag | False | Linear learning rate scheduling (default uses cosine scheduling) |
| `--label-smoothing` | float | `0.0` | Label smoothing epsilon |
| `--single-cls` | flag | False | Treat multi-class data as single-class training |
| `--freeze` | int list | `[0]` | Freeze specified layers (for fine-tuning) |
| `--image-weights` | flag | False | Use weighted image selection for training |
| `--noautoanchor` | flag | False | Disable automatic anchor calculation |
| `--novaleach` | flag | False | Do not validate each epoch |
| `--notest` | flag | False | Only test at final epoch |
| `--notonlybest` | flag | False | Save more than just best and last models |
| `--nosave` | flag | False | Only save final checkpoint |
| `--earlystop` | int | `50` | Early stop: number of times best model not updated |
| `--conf-thres` | float | `0.005` | Confidence threshold (filter low confidence boxes during training) |
| `--iou-thres` | float | `0.5` | NMS IoU threshold |
| `--save-period` | int | `-1` | Save model every N epochs (-1 to disable) |
| `--evolve` | flag | False | Hyperparameter evolution |

### Testing Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--weights` | str | `''` | Model weights path (required) |
| `--data` | str | `''` | Data configuration file path (required) |
| `--batch-size` | int | `1` | Batch size |
| `--img-size` | int list | `[640, 640]` | Input image size |
| `--conf-thres` | float | `0.005` | Confidence threshold |
| `--iou-thres` | float | `0.5` | NMS IoU threshold |
| `--task` | str | `val` | Task type (`train`/`val`/`test`) |
| `--device` | str | `''` | Computing device |
| `--augment` | flag | False | Test-time data augmentation |
| `--verbose` | flag | False | Verbose output (show mAP by class) |
| `--save-txt` | flag | False | Save detection results to `.txt` file |
| `--save-json` | flag | False | Save COCO format JSON results |
| `--save-hybrid` | flag | False | Save label+prediction hybrid results |
| `--save-conf` | flag | False | Save confidence in `.txt` labels |
| `--single-cls` | flag | False | Single-class mode |
| `--project` | str | `runs/test` | Results save directory |
| `--name` | str | `exp` | Experiment name |
| `--exist-ok` | flag | False | Allow overwriting existing directory |
| `--excel` | str | `test_result.xlsx` | Excel results file path |

### Inference Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--weights` | str list | `''` | Model weights path (required, can be multiple) |
| `--source` | str | `''` | Input source (image/video/folder/camera/URL) |
| `--img-size` | int list | `[640, 640]` | Input image size |
| `--conf-thres` | float | `0.5` | Confidence threshold |
| `--iou-thres` | float | `0.5` | NMS IoU threshold |
| `--device` | str | `''` | Computing device |
| `--view-img` | flag | False | Display results |
| `--save-txt` | flag | False | Save results to `.txt` file |
| `--save-conf` | flag | False | Save confidence to `.txt` file |
| `--nosave` | flag | False | Don't save images/videos |
| `--classes` | int list | None | Only detect specified classes (e.g., `--classes 0 1 2`) |
| `--agnostic-nms` | flag | False | Class-agnostic NMS |
| `--augment` | flag | False | Inference-time augmentation |
| `--trace` | flag | False | Model tracing (optimize inference speed) |
| `--project` | str | `runs/detect` | Results save directory |
| `--name` | str | `exp` | Experiment name |
| `--exist-ok` | flag | False | Allow overwriting existing directory |

**source Parameter Supported Formats**:
- Image: `path/to/image.jpg`
- Video: `path/to/video.mp4`
- Folder: `path/to/images/`
- Camera: `0` or `1` (camera index)
- URL: `http://...` or `rtsp://...`
- Image List: `path/to/list.txt`

### Export Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--weights` | str | `''` | Model weights path (required) |
| `--img-size` | int list | `[640, 640]` | Image size for export |
| `--batch-size` | int | `1` | Batch size |
| `--device` | str | `cpu` | Export device |
| `--dynamic` | flag | False | Dynamic ONNX axes (dynamic input size) |
| `--dynamic-batch` | flag | False | Dynamic batch size (for TensorRT/ONNX Runtime) |
| `--simplify` | flag | False | Simplify ONNX model |
| `--end2end` | flag | False | Export end-to-end ONNX (include NMS) |
| `--include-nms` | flag | False | Include NMS layer |
| `--no-grid` | flag | False | Don't export Detect layer grid |
| `--max-wh` | int | None | NMS max width/height (None for TensorRT, int for ONNX Runtime) |
| `--topk-all` | int | `100` | Top-k objects per image to keep |
| `--iou-thres` | float | `0.5` | NMS IoU threshold |
| `--conf-thres` | float | `0.25` | NMS confidence threshold |
| `--fp16` | flag | False | CoreML FP16 half-precision export |
| `--int8` | flag | False | CoreML INT8 quantization |

**Export Examples**
```bash
# Export ONNX
python export.py --weights best.pt --img-size 640

# Export dynamic batch ONNX
python export.py --weights best.pt --dynamic-batch --img-size 640

# Export end-to-end ONNX (include NMS)
python export.py --weights best.pt --end2end --img-size 640

# Export FP16 ONNX
python export.py --weights best.pt --fp16
```

### Hyperparameter Configuration

Hyperparameter configuration file is located at `data/hyp.yaml`, detailed description as follows:

#### Optimizer Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lr0` | `0.01` | Initial learning rate (SGD recommended 1e-2, Adam recommended 1e-3) |
| `lrf` | `0.1` | Final learning rate factor (`final_lr = lr0 * lrf`) |
| `momentum` | `0.937` | SGD momentum / Adam beta1 |
| `weight_decay` | `0.0005` | Weight decay (L2 regularization) |
| `warmup_epochs` | `3.0` | Warmup epochs (can be decimal) |
| `warmup_momentum` | `0.8` | Warmup initial momentum |
| `warmup_bias_lr` | `0.1` | Warmup initial bias learning rate |

#### Loss Function Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `box` | `0.05` | Bounding box loss weight |
| `cls` | `0.3` | Classification loss weight |
| `cls_pw` | `1.0` | Classification BCE loss positive weight |
| `obj` | `0.7` | Object confidence loss weight (scaled with pixels) |
| `obj_pw` | `1.0` | Object BCE loss positive weight |
| `iou_t` | `0.20` | IoU training threshold |
| `anchor_t` | `4.0` | Anchor-multiple threshold |
| `fl_gamma` | `0.0` | Focal Loss gamma (0.0 means not using Focal Loss) |

#### Data Augmentation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hsv_h` | `0.015` | HSV-Hue augmentation (± fraction) |
| `hsv_s` | `0.7` | HSV-Saturation augmentation (± fraction) |
| `hsv_v` | `0.4` | HSV-Value augmentation (± fraction) |
| `degrees` | `0.0` | Rotation degrees (± degrees) |
| `translate` | `0.2` | Translation (± fraction) |
| `scale` | `0.9` | Scale (± gain) |
| `shear` | `0.0` | Shear (± degrees) |
| `perspective` | `0.0` | Perspective transformation (± fraction, range 0-0.001) |
| `flipud` | `0.0` | Up-down flip probability |
| `fliplr` | `0.5` | Left-right flip probability |
| `mosaic` | `1.0` | Mosaic augmentation probability |
| `mixup` | `0.15` | Mixup augmentation probability |
| `copy_paste` | `0.0` | Copy-Paste augmentation probability |
| `paste_in` | `0.15` | Paste-in augmentation probability (0 for faster training) |

#### Training Strategy Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `loss_ota` | `1` | Use ComputeLossOTA (1=use, 0=don't use) |

**Hyperparameter Tuning Suggestions**:
- **Small Dataset**: Increase `mosaic`, `mixup` and other augmentation probabilities
- **Large Dataset**: Decrease augmentation probabilities, speed up training
- **Small Object Detection**: Increase `mosaic`, `paste_in` probabilities
- **High Precision Needs**: Increase `box`, `cls` loss weights
- **Fast Training**: Set `loss_ota=0`, `paste_in=0`

---

---

## 📁 Project Structure

```
QuuDet/
│
├── cfg/                         # ⚙️ Configuration Files Directory
│   ├── component/              # Component configurations (freely combinable)
│   │   ├── backbone/           # 20+ Backbone configurations
│   │   │   ├── yolov11-backbone.yaml
│   │   │   ├── yolov8-backbone.yaml
│   │   │   ├── yolov7-backbone.yaml
│   │   │   └── ...             # More backbone configs
│   │   ├── neck/               # 22+ Neck configurations
│   │   │   ├── yolov11-neck.yaml
│   │   │   ├── fpn-neck.yaml
│   │   │   ├── pafpn-neck.yaml
│   │   │   └── ...             # More neck configs
│   │   └── head/               # 12+ Head configurations
│   │       ├── yolo-anchor-free-head.yaml
│   │       ├── yolo-anchor-free-segment-head.yaml  # Instance segmentation
│   │       ├── yolo-anchor-free-obb-head.yaml      # Oriented detection
│   │       ├── yolov7-head.yaml
│   │       ├── yolov10-detect-head.yaml
│   │       ├── yolov12-detect-head.yaml
│   │       └── ...             # More head configs
│   └── model/                  # Complete model configurations
│       ├── yolov11.yaml        # YOLOv11 series
│       ├── yolov12.yaml        # YOLOv12 series
│       ├── yolov13.yaml        # YOLOv13 series
│       ├── yolov8.yaml         # YOLOv8 series (detection)
│       ├── yolov8-segment.yaml # YOLOv8 instance segmentation
│       ├── yolov8-obb.yaml     # YOLOv8 oriented detection
│       ├── yolov8-cls.yaml    # YOLOv8 classification
│       ├── yolov7.yaml         # YOLOv7 series
│       ├── yolov5.yaml         # YOLOv5 series
│       ├── yolov4.yaml         # YOLOv4 series
│       ├── yolov3.yaml         # YOLOv3
│       ├── yolov2.yaml         # YOLOv2
│       ├── yolov1.yaml         # YOLOv1
│       ├── unet-yk.yaml        # UNet semantic segmentation
│       ├── unet-yk-sdp.yaml    # UNet + SDP module
│       ├── darknet53-cls.yaml  # DarkNet53 classification
│       └── ...                 # More custom models
│
├── data/                        # 📊 Data Configurations and Hyperparameters
│   ├── coco.yaml               # COCO dataset config
│   ├── voc.yaml                # VOC dataset config
│   ├── water.yaml              # Custom dataset example
│   ├── hyp.yaml                # Standard hyperparameter config
│   ├── hyp.tiny.yaml           # Lightweight hyperparameter config
│   └── scripts/                # Data processing scripts
│
├── models/                      # 🧠 Core Model Code
│   ├── __init__.py             # Module initialization
│   ├── yolo.py                 # YOLO main class (1713 lines)
│   ├── common.py               # Common modules (Conv, C3, SPPF, etc.)
│   ├── block.py                # Custom block definitions
│   ├── conv.py                 # Convolution layer variants
│   ├── transformer.py          # Transformer modules
│   ├── experimental.py         # Experimental features
│   └── util.py                 # Model utility functions
│
├── utils/                       # 🛠️ Utility Functions Library
│   ├── __init__.py             # Module initialization
│   ├── datasets.py             # Dataset loading and augmentation
│   ├── loss.py                 # Loss functions (2700+ lines)
│   │                           # - Anchor-based Loss
│   │                           # - SimOTA Loss
│   │                           # - TAL-OTA Loss
│   │                           # - v8SegmentationLoss (instance segmentation)
│   │                           # - v8OBBLoss (oriented detection)
│   ├── metrics.py              # Evaluation metrics (mAP, IoU, etc.)
│   ├── general.py              # General utility functions
│   ├── plots.py                # Visualization tools
│   ├── torch_utils.py          # PyTorch utility functions
│   ├── activations.py          # Activation functions
│   ├── autoanchor.py           # Automatic anchor calculation
│   ├── add_nms.py              # NMS addition tool
│   ├── tal.py                  # TAL (Task-Aligned) tools
│   ├── utils_metrics.py        # Additional evaluation tools
│   ├── aws/                    # AWS deployment tools
│   │   ├── __init__.py
│   │   ├── resume.py           # Training resume
│   │   ├── mime.sh
│   │   └── userdata.sh
│   └── wandb_logging/          # Weights & Biases logging
│       ├── __init__.py
│       ├── wandb_utils.py
│       └── log_dataset.py
│
├── tool/                        # 🔨 Data Conversion Tools
│   ├── detect_xml2yolo.py      # VOC XML to YOLO format
│   ├── seg_json2png.py         # Labelme JSON to PNG labels
│   ├── coco_convert_yolo.py    # COCO to YOLO format
│   └── voc_covert_yolo.py      # VOC to YOLO format
│
├── runs/                        # 📁 Run Results (auto-generated)
│   ├── train/                  # Training results
│   │   ├── exp/                # Experiment 1
│   │   │   ├── weights/        # Model weights
│   │   │   │   ├── best.pt     # Best model
│   │   │   │   └── last.pt     # Last epoch model
│   │   │   ├── *.yaml          # Config file backup
│   │   │   ├── results.txt     # Training logs
│   │   │   └── *.jpg/*.png     # Training curves and samples
│   │   └── exp2/               # Experiment 2
│   ├── test/                   # Testing results
│   │   └── exp/
│   │       ├── *.txt           # Detection results
│   │       ├── *.jpg/*.png     # Visualization results
│   │       └── results.xlsx    # Excel statistics
│   └── detect/                 # Inference results
│       └── exp/
│           ├── *.jpg/*.png     # Detection result images
│           └── labels/         # Label files
│
├── logs/                        # 📊 TensorBoard Logs (auto-generated)
│   └── [timestamp]/            # Logs organized by timestamp
│       └── events.out.tfevents.*
│
├── 🎯 Object Detection Scripts
├── train.py                     # Training script
├── test.py                      # Testing script
├── detect.py                    # Inference script
├── export.py                    # Model export (ONNX/TensorRT/CoreML)
├── test_onnx.py                 # ONNX model testing
│
├── 🖼️ Image Segmentation Scripts
├── train_seg.py                 # Semantic segmentation training
├── test_seg.py                  # Semantic segmentation testing
├── detect_seg.py                # Semantic segmentation inference
│
├── 🎯 Instance Segmentation (YOLOv8-Segment)
│   # Use train.py with yolov8-segment.yaml model
│   # Automatically uses v8SegmentationLoss
│
├── 🔄 Oriented Detection (YOLOv8-OBB)
│   # Use train.py with yolov8-obb.yaml model
│   # Automatically uses v8OBBLoss
│
├── 🏷️ Image Classification Scripts
├── train_cls.py                 # Classification training
├── test_cls.py                  # Classification testing
├── detect_cls.py                # Classification inference
│
├── 📄 Project Documentation
├── README.md                    # English documentation
├── README_Zh.md                 # Chinese documentation
├── requirements.txt             # Python dependencies
└── LICENSE                      # MIT License
```

---

## 📊 Evaluation Metrics

### Object Detection Metrics

- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
- **mAP@0.5:0.95**: Mean Average Precision at IoU thresholds from 0.5 to 0.95 (step 0.05)
- **Precision**: Precision = TP / (TP + FP)
- **Recall**: Recall = TP / (TP + FN)
- **F1-Score**: F1 = 2 * (Precision * Recall) / (Precision + Recall)

### Instance Segmentation Metrics

- **mAP@0.5**: Mean Average Precision for masks at IoU 0.5
- **mAP@0.5:0.95**: Mean Average Precision for masks at IoU 0.5:0.95
- **Mask IoU**: Intersection over Union for predicted masks

### Oriented Detection Metrics

- **mAP@0.5**: Mean Average Precision for rotated boxes at IoU 0.5
- **mAP@0.5:0.95**: Mean Average Precision for rotated boxes at IoU 0.5:0.95
- **Rotated IoU**: IoU calculation using probiou for rotated bounding boxes

### Semantic Segmentation Metrics

- **mIoU**: Mean Intersection over Union
- **Pixel Accuracy**: Pixel accuracy
- **Dice Coefficient**: Dice coefficient

### Image Classification Metrics

- **Top-1 Accuracy**: Top-1 accuracy
- **Top-5 Accuracy**: Top-5 accuracy

---

## 🔍 Frequently Asked Questions (FAQ)

### Q1: What to do when running out of GPU memory during training?

**Solutions**:
1. Reduce `--batch-size` (e.g., from 16 to 8 or 4)
2. Reduce `--img-size` (e.g., from 640 to 416 or 320)
3. Use gradient accumulation (requires code modification)
4. Use `--fabric` to enable mixed precision training

### Q2: How to choose the right model?

**Recommendations**:
- **Speed Priority**: YOLOv11n, YOLOv8n, YOLOv5s
- **Accuracy Priority**: YOLOv11x, YOLOv8x, YOLOv7
- **Balanced**: YOLOv11m, YOLOv8m

### Q3: How to improve small object detection performance?

**Methods**:
1. Use larger input size (`--img-size 1280`)
2. Increase Mosaic and Mixup augmentation probabilities
3. Use multi-scale training (`--multi-scale`)
4. Adjust anchors (if using anchor-based models)
5. Use higher resolution Backbone

### Q4: What to do when loss doesn't decrease during training?

**Troubleshooting Steps**:
1. Check if data annotations are correct
2. Lower learning rate (modify `lr0` in `hyp.yaml`)
3. Increase training epochs
4. Check if data augmentation is too aggressive
5. Use pre-trained model initialization

### Q5: How to export ONNX model for deployment?

```bash
# Basic export
python export.py --weights best.pt --img-size 640

# Dynamic batch (TensorRT/ONNX Runtime)
python export.py --weights best.pt --dynamic-batch --img-size 640

# End-to-end export (include NMS)
python export.py --weights best.pt --end2end --img-size 640
```

### Q6: What data formats are supported?

**Object Detection**: YOLO format (txt labels: `class_id x y w h`)
**Instance Segmentation**: Polygon format (txt labels: `class_id x1 y1 x2 y2 ... xn yn`)
**Oriented Detection (OBB)**: Rotated box format (txt labels: `class_id x y w h angle`)
**Semantic Segmentation**: PNG labels (8-bit depth)
**Classification**: Folder structure (one folder per class)

---

## 🤝 Contributing

Contributions are welcome! Feel free to submit code, report issues, or suggest improvements.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details

---

## 🙏 Acknowledgments

This project references the following excellent open-source projects:

<details><summary> <b>Expand</b> </summary>

- [Darknet](https://github.com/AlexeyAB/darknet)
- [YOLOv7](https://github.com/WongKinYiu/yolov7)
- [YOLOv5](https://github.com/ultralytics/yolov5)
- [YOLOv8](https://github.com/ultralytics/yolov8)
- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)
- [Slim-neck by GSConv](https://github.com/AlanLi1997/Slim-neck-by-GSConv)

</details>

---

---

## 📚 Reference Papers

<details><summary> <b>Expand</b> </summary>

1. Redmon, J., et al. "You only look once: Unified, real-time object detection." CVPR 2016.
2. Redmon, J., & Farhadi, A. "YOLO9000: better, faster, stronger." CVPR 2017.
3. Redmon, J., & Farhadi, A. "Yolov3: An incremental improvement." arXiv 2018.
4. Bochkovskiy, A., et al. "Yolov4: Optimal speed and accuracy of object detection." arXiv 2020.
5. Li, C., et al. "YOLOv6: A single-stage object detection framework for industrial applications." arXiv 2022.
6. Wang, C. Y., et al. "YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors." CVPR 2023.
7. Li, H., et al. "Slim-neck by GSConv: A better design paradigm of detector architectures for autonomous vehicles." arXiv 2022.

For more references, please check the [README_Zh.md](README_Zh.md) file.
 
 </details>

---

## 📞 Contact

For questions or suggestions, please contact us via:

- Submit an [Issue](https://github.com/your-repo/QuuDet/issues)
- Email: your-email@example.com

---

<div align="center">

**If this project is helpful to you, please give us a ⭐ Star!**

Made with ❤️ by QuuDet Team

</div>
