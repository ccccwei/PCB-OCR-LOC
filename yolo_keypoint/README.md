# YOLO Keypoint 芯片四角点检测

## 项目结构

```
yolo_keypoint/
├── annotator.py      # 标注工具
├── dataset.yaml      # 数据集配置
├── train.py          # 训练脚本
├── predict.py        # 推理脚本
├── data/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
```

## 1. 标注数据

```bash
# 标注图片，输出到 labels 目录
python annotator.py /path/to/images -o /path/to/labels

# 操作说明：
# - 鼠标左键：按顺序点击 TL → TR → BR → BL
# - 鼠标右键：删除最近的点
# - R：重置当前图
# - S / Enter：保存并下一张
# - A：上一张
# - N：下一张（不保存）
# - D：删除当前标注
# - Q / ESC：退出
```

## 2. 准备数据集

标注完成后，按 YOLO 格式组织：

```
data/
├── images/
│   ├── train/   # 80% 图片
│   └── val/     # 20% 图片
└── labels/
    ├── train/   # 对应的标注
    └── val/
```

## 3. 训练

```bash
python train.py --data dataset.yaml --epochs 100
```

## 4. 推理

```bash
python predict.py model.pt input.png -o output.png
```

## 标注格式

YOLO Keypoint 格式（每行一个目标）：
```
<class> <cx> <cy> <w> <h> <x1> <y1> <v1> <x2> <y2> <v2> <x3> <y3> <v3> <x4> <y4> <v4>
```

- `class`: 类别 ID（0 = chip）
- `cx, cy, w, h`: 归一化的边界框
- `x1-x4, y1-y4`: 四个角点坐标（归一化）
- `v1-v4`: 可见性（2=可见, 1=遮挡, 0=不存在）
