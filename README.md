# Retinex-Attention-YOLOv8 Steel Surface Defect Detection

基于 **Retinex-Attention YOLOv8（YOLOv8s + CBAM）** 的钢铁表面缺陷检测系统（NEU-DET 六类缺陷：裂纹、夹杂、斑块、点蚀、压入氧化皮、划痕），包含完整源码、定制 `ultralytics` 模块、PyQt5 桌面检测界面、最终训练权重及 NEU-DET（YOLO / VOC 双格式）数据集。

## 目录结构

```text
Retinex-Attention-YOLOv8-SteelDefect/
├── code_yolov8/                                  # 主程序、PyQt5 UI、Retinex 图像增强、定制 ultralytics 源码
│   ├── main.py                                   # 主入口（PyQt5 检测界面）
│   ├── inferer.py                                # 推理封装
│   ├── config/configs.yaml                       # 默认配置（指向 CBAM-2 最终权重）
│   ├── ultralytics/                              # 定制 Ultralytics（含 CBAM / SE 等注意力模块）
│   └── weights/
│       ├── yolov8s-attention-CBAM-2.yaml/weights/best.pt   # 最终主模型权重 (21.5 MB)
│       ├── yolov8s.yaml/weights/best.pt                    # YOLOv8s 基线权重 (21.6 MB)
│       └── yolov5s.yaml/weights/best.pt                    # YOLOv5s 对比权重 (13.8 MB)
└── data/
    └── NEU-DET/                                  # 钢铁表面缺陷数据集
        ├── yolo/                                 # YOLO 格式（train/val，coco_NEU_DET.yaml 直接指向此处）
        ├── VOC/                                  # 原始 Pascal VOC 格式（IMAGES + ANNOTATIONS）
        └── test/                                 # 测试样例图片
```

详细安装与使用说明请参阅 [`code_yolov8/README.md`](code_yolov8/README.md)。
