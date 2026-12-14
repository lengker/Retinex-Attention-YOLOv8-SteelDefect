# 基于Retinex-Attention YOLOv8算法的钢铁表面缺陷检测系统

> 基于Retinex-Attention YOLOv8算法 | 检测精度87.6% | 实时推理45FPS

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

##  核心特性

-  **高精度检测**：基于改进YOLOv8-CBAM，mAP@0.5达87.6%
-  **实时处理**：GPU推理速度45FPS，满足工业实时要求
-  **六大缺陷类型**：裂纹、夹杂、斑块、点蚀、压入氧化皮、划痕
-  **图像增强算法**：多尺度Retinex + 偏振光模拟，抑制反光85%+
-  **友好界面**：PyQt5 GUI，支持单图/批量/视频检测
-  **数据导出**：支持Excel/CSV/JSON/统计报告多种格式

---


###  环境安装

```bash
# 克隆项目
cd steel-defect-detection/code_yolov8

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 下载模型

将预训练模型放置到以下路径：
```
./weights/yolov8s-attention-CBAM-2.yaml/weights/best.pt
```

### 运行程序

```bash
python main.py
```

启动后通过GUI界面进行检测操作。

---

##  使用示例

### 单张图片检测

```python
from inferer import YOLOV8_infer

# 初始化模型
model = YOLOV8_infer(
    weights='./weights/yolov8s-attention-CBAM-2.yaml/weights/best.pt',
    device=0,  # GPU设备号，CPU用'cpu'
    verbose=False
)

# 读取图像
import cv2
img = cv2.imread('test.jpg')

# 推理
results = model.infer(img, conf_thres=0.4)

# 结果格式：[['类别', 置信度, [x1, y1, x2, y2]], ...]
print(results)
```

### 图像增强预处理

```python
from Retinex_plus import metal_defect_enhance_pipeline

# 读取图像
img = cv2.imread('input.jpg')

# 五级增强流水线
enhanced_img = metal_defect_enhance_pipeline(img)

# 保存结果
cv2.imwrite('enhanced.jpg', enhanced_img)
```

### 微小缺陷检测

```python
from small_detection import precise_defect_detection_with_attention

# 检测微小缺陷
result = precise_defect_detection_with_attention('small.jpg')

# 自动生成可视化对比图：defect_comparison_attention.jpg
```

---

##  项目结构

```
yolov8/
├── main.py                    # 主程序入口
├── UI.py                      # PyQt5界面定义
├── inferer.py                 # YOLOv8推理引擎
├── Retinex plus.py            # 图像增强算法 
├── small detection.py         # 微小缺陷检测 
├── tools.py                   # 工具函数
├── config/
│   └── configs.yaml           # 配置文件
├── weights/                   # 模型文件目录
├── img/                       # 测试图像
├── output/                    # 检测结果输出
├── logs/                      # 运行日志
└── 技术实现文档.md             # 详细技术文档 
```

---

##  性能指标

| 指标 | 数值 | 说明 |
|-----|------|------|
| **平均精度 (mAP@0.5)** | 87.6% | 六大缺陷类型平均 |
| **推理速度 (GPU)** | 45 FPS | RTX 3080, 640×640 |
| **推理速度 (CPU)** | 12 FPS | i7-10700K |
| **模型大小** | 22.5 MB | 适合边缘设备部署 |
| **最小检测尺寸** | 3像素 | 微小缺陷也能识别 |

---

##  配置说明

编辑 `config/configs.yaml` 调整参数：

```yaml
CONFIG:
  MODE: 'project'          # 运行模式
  MODEL: 'YOLOV8'          # 模型类型
  DEVICE: 0                # GPU设备号 (CPU用'cpu')

YOLOV8:
  WEIGHT: './weights/yolov8s-attention-CBAM-2.yaml/weights/best.pt'
  CONF: 0.4                # 置信度阈值 (0.0-1.0)
  CLASSES: None            # 检测类别 (None=全部)
```

**调优建议**：
- 高灵敏度场景：`CONF: 0.3`（增加检测，可能误检）
- 高精度场景：`CONF: 0.5`（减少误检，可能漏检）
- 推荐平衡值：`CONF: 0.4`

---

##  算法亮点

### 1. CBAM注意力机制

```
通道注意力 → 强化重要特征通道
    ↓
空间注意力 → 聚焦关键空间区域
    ↓
微小缺陷检测能力提升5.3%
```

### 2. 多尺度Retinex增强

```python
# 自适应参数调整
σ_new = σ × [1 + 2×(mean_brightness - 0.5)]  # 亮度自适应
α_new = α × [0.5 + 2×(1 - mean_brightness)]   # 色彩恢复

# 效果
- 反光抑制：85%+
- 细节增强：3-5倍对比度提升
```

### 3. 梯度域注意力

```python
# 模拟人眼注意力机制
attention_map = equalizeHist(√(Sobel_x² + Sobel_y²))

# 优势
✓ 无需训练，泛化性强
✓ 计算速度快（纯数学运算）
✓ 可解释性强（梯度=边缘）
```

---

##  对比实验

| 方法 | mAP@0.5 | 推理速度 | 优势 |
|-----|---------|---------|-----|
| YOLOv5s | 82.1% | 50 FPS | 轻量快速 |
| YOLOv8s | 85.3% | 45 FPS | 精度提升 |
| **YOLOv8s-CBAM (本系统)** | **87.6%** | 43 FPS | **精度最高** |
| Faster R-CNN | 84.5% | 10 FPS | 精度高但慢 |

---

##  详细文档

- **技术实现文档**：[技术实现文档.md](./技术实现文档.md) - 完整技术细节与算法原理
- **算法注释**：
  - [Retinex plus.py](./Retinex%20plus.py) - 详细注释的图像增强算法
  - [small detection.py](./small%20detection.py) - 详细注释的微小缺陷检测

---

##  算法论文基础

- **YOLOv8**: Ultralytics (2023)
- **CBAM**: Woo et al., ECCV 2018
- **Retinex Theory**: Land & McCann (1971)
- **NEU-DET数据集**: Song et al. (2013)

---