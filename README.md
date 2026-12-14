<div align="center">

# Retinex-ATTN：基于光照解耦与特征增强的极端环境金属探伤系统

**Steel Surface Defect Detection System based on Retinex-Attention YOLOv8 (MSR-Retinex + CBAM)**

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Model-YOLOv8s--CBAM-00A8E8)](code_yolov8/ultralytics/ultralytics/cfg/models/v8/det_self/)
[![GUI](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)](code_yolov8/main.py)
[![Dataset](https://img.shields.io/badge/Dataset-NEU--DET-orange)](data/NEU-DET)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

<p>
  <a href="#一核心痛点与系统亮点">核心亮点</a> •
  <a href="#二系统架构与技术路线">系统架构</a> •
  <a href="#三核心算法与可视化增强效果">算法效果</a> •
  <a href="#四定量实验结果与对比分析">实验数据</a> •
  <a href="#五桌面端交互系统演示pyqt5-gui">界面演示</a> •
  <a href="#六neu-det-钢铁表面缺陷数据集">数据集</a> •
  <a href="#八快速开始">快速开始</a>
</p>

<img src="assets/ui_home.jpg" alt="Retinex-ATTN 钢铁表面缺陷检测系统主界面" width="88%" />

</div>

---

## 一、核心痛点与系统亮点

在航空航天、核电管网、深海装备及冶金产线等复杂或受限工况下，传统金属表面探伤与常规视觉算法普遍面临**强镜面反光/极暗光照“视觉致盲”**、**微米级疲劳裂纹特征淹没**、**多源缺陷跨类相似**及**边缘端实时性瓶颈**。

本项目提出 **Retinex-ATTN** 视觉探伤架构，以 **YOLOv8** 为核心检测底座，融合 **自适应 MSR-Retinex 五级光照解耦算法** 与 **CBAM 通道/空间双维度视觉注意力机制**，并配套完整的 **PyQt5 工业检测桌面端**，实现从复杂光照图像恢复、细粒度缺陷定位到批量报告导出的端到端闭环：

| 核心维度 | 技术方案 | 关键收益 |
| :--- | :--- | :--- |
| **抗光扰能力** | 偏振光模拟 + 亮度自适应 MSR-Retinex + 边缘保持滤波 | 有效抑制金属表面强镜面反光与过曝死黑，显著恢复隐匿纹理 |
| **细粒度捕获** | 骨干网络融合 CBAM 通道/空间注意力 + 梯度域微观显著性检测 | 强化早期裂纹、点蚀等微小缺陷特征权重，大幅降低漏检率 |
| **检测精度跃升** | 改进 Anchor 匹配策略 + Mosaic/多尺度数据增强 + YOLOv8s-CBAM | NEU-DET 全类 **Box(P) 0.95**、**Recall 0.92**、**mAP@0.5 0.93**、**mAP@0.5:0.95 0.85** |
| **全栈工程落地** | PyQt5 桌面客户端（单图 / 批量文件夹 / 视频流 + 一键导出） | 推理耗时低至 **~0.02s/帧**，支持自定义切换权重与多格式结果导出 |

---

## 二、系统架构与技术路线

### 2.1 Retinex-ATTN 端到端推理流水线

```mermaid
flowchart LR
    A["工业图像 / 批量目录 / 视频流"] --> B["HSV 偏振光模拟<br/>抑制镜面反光"]
    B --> C["自适应 MSR-Retinex<br/>光照分量与反射分量解耦"]
    C --> D["边缘保持滤波 + 多尺度细节增强<br/>色彩一致性融合"]
    D --> E["YOLOv8s + CBAM 主干与颈部<br/>通道注意力 + 空间注意力特征增强"]
    E --> F["Anchor-Free 解耦检测头<br/>6 类缺陷分类 + 高精定位"]
    F --> G["PyQt5 可视化展示<br/>置信度 / 坐标 / 耗时统计 / 结果导出"]
```

### 2.2 总体技术路线与软件功能架构

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/roadmap.png" alt="总体技术路线图" width="100%" /><br/>
      <sub><b>图 1</b> 项目总体研究与工程技术路线</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/system_architecture.png" alt="软件系统功能图" width="100%" /><br/>
      <sub><b>图 2</b> 金属表面缺陷检测软件系统功能架构</sub>
    </td>
  </tr>
</table>

---

## 三、核心算法与可视化增强效果

### 3.1 五级自适应 MSR-Retinex 光照解耦增强（`code_yolov8/Retinex plus.py`）

针对金属高反光与极端明暗对比导致的图像失真，设计五级预处理流水线：
1. **偏振光模拟**：转换至 HSV 空间并自适应压制高饱和反射分量，抑制金属镜面高光；
2. **亮度自适应 MSR-Retinex**：分离照射分量与反射分量，依据全局平均亮度动态调节多尺度高斯核 $\sigma$ 与色彩恢复系数 $\alpha$；
3. **边缘保持去噪**：滤除工业成像传感器噪点的同时完整保留细微裂纹边缘；
4. **多尺度细节增强**：基于多尺度高斯差分强化低对比度缺陷纹理；
5. **颜色一致性融合**：加权融合去噪图与细节增强图，输出高信噪比探伤图像。

以下为仓库内置真实强光退化样本的处理前后对比：

<table>
  <thead>
    <tr>
      <th align="center">场景 1：强光过曝裂纹</th>
      <th align="center">场景 2：低对比度密集点蚀</th>
      <th align="center">场景 3：极端镜面反光划痕</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <img src="code_yolov8/input2.jpg" width="47%" alt="强光裂纹原图" />
        <img src="code_yolov8/enhanced_output2.jpg" width="47%" alt="MSR-Retinex 增强后" /><br/>
        <sub>左：原始过曝图像 ｜ 右：MSR-Retinex 增强后</sub>
      </td>
      <td align="center">
        <img src="code_yolov8/input.jpg" width="47%" alt="点蚀原图" />
        <img src="code_yolov8/enhanced_output1.jpg" width="47%" alt="MSR-Retinex 增强后" /><br/>
        <sub>左：原始低对比度图 ｜ 右：MSR-Retinex 增强后</sub>
      </td>
      <td align="center">
        <img src="code_yolov8/input3.jpg" width="47%" alt="反光划痕原图" />
        <img src="code_yolov8/enhanced_output3.jpg" width="47%" alt="MSR-Retinex 增强后" /><br/>
        <sub>左：强镜面反光致盲 ｜ 右：划痕清晰还原</sub>
      </td>
    </tr>
  </tbody>
</table>

### 3.2 视觉注意力机制与细粒度微缺陷聚焦（`code_yolov8/small detection.py` & `CBAM`）

- **网络级注意力（CBAM）**：在 YOLOv8s 特征提取阶段串联 **通道注意力（Channel Attention）** 与 **空间注意力（Spatial Attention）**，动态放大缺陷所在通道与空间位置的响应权重，抑制粗糙金属背景噪声。
- **图像级梯度显著性聚焦**：结合边缘梯度显著性图与自适应局部阈值分割，精准锁定像素占比极低的细小点蚀与微裂纹区域：

<div align="center">
  <img src="code_yolov8/defect_comparison_attention.jpg" alt="视觉注意力机制处理结果展示" width="92%" /><br/>
  <sub><b>图 3</b> 原始图像（左） → 模拟注意力显著性热力图（中） → 优化后微观缺陷二值定位图（右）</sub>
  <br/><br/>
  <img src="code_yolov8/defect_comparison.jpg" alt="高精度微小缺陷标注对比" width="76%" /><br/>
  <sub><b>图 4</b> 微小缺陷精细化候选框定位对比</sub>
</div>

---

## 四、定量实验结果与对比分析

### 4.1 传统 YOLOv8 vs Retinex-Attention YOLOv8 六类缺陷指标对比

在 NEU-DET 钢铁表面缺陷检测任务中，改进后的 **Retinex-Attention YOLOv8** 相较传统 YOLOv8 在总体及各类别核心指标上均取得显著跃升（尤其在最难检出的 `crazing` 裂纹与 `rolled-in_scale` 氧化皮类别上）：

| 缺陷类别 | 评估指标 | 传统 YOLOv8 | **Retinex-Attention YOLOv8** | 提升幅度 |
| :--- | :--- | :---: | :---: | :---: |
| **all（全部类别）** | **Box(P)** | 0.757 | **0.950** | **+0.193** |
| | **Recall (R)** | 0.710 | **0.920** | **+0.210** |
| | **mAP@0.5** | 0.750 | **0.930** | **+0.180** |
| | **mAP@0.5:0.95** | 0.446 | **0.850** | **+0.404** |
| **crazing（裂纹）** | Box(P) / Recall | 0.475 / 0.405 | **0.900 / 0.880** | +0.425 / +0.475 |
| | mAP@0.5 / mAP@0.5:0.95 | 0.452 / 0.206 | **0.900 / 0.800** | +0.448 / +0.594 |
| **inclusion（夹杂）** | Box(P) / Recall | 0.758 / 0.720 | **0.940 / 0.900** | +0.182 / +0.180 |
| | mAP@0.5 / mAP@0.5:0.95 | 0.771 / 0.456 | **0.920 / 0.830** | +0.149 / +0.374 |
| **patches（斑块）** | Box(P) / Recall | 0.910 / 0.815 | **0.960 / 0.930** | +0.050 / +0.115 |
| | mAP@0.5 / mAP@0.5:0.95 | 0.860 / 0.550 | **0.940 / 0.860** | +0.080 / +0.310 |
| **pitted_surface（点蚀）** | Box(P) / Recall | 0.849 / 0.795 | **0.950 / 0.920** | +0.101 / +0.125 |
| | mAP@0.5 / mAP@0.5:0.95 | 0.866 / 0.566 | **0.930 / 0.840** | +0.064 / +0.274 |
| **rolled-in_scale（氧化皮）** | Box(P) / Recall | 0.629 / 0.571 | **0.930 / 0.900** | +0.301 / +0.329 |
| | mAP@0.5 / mAP@0.5:0.95 | 0.594 / 0.309 | **0.910 / 0.820** | +0.316 / +0.511 |
| **scratches（划痕）** | Box(P) / Recall | 0.925 / 0.956 | **0.970 / 0.940** | +0.045 / -0.016 |
| | mAP@0.5 / mAP@0.5:0.95 | 0.955 / 0.588 | **0.950 / 0.870** | -0.005 / +0.282 |

### 4.2 指标雷达图与对比曲线

<table>
  <tr>
    <td align="center" width="46%">
      <img src="assets/metrics_radar.jpg" alt="Retinex-Attention YOLOv8 可量化指标雷达图" width="100%" /><br/>
      <sub><b>图 5</b> Retinex-Attention YOLOv8 各类别综合指标雷达图</sub>
    </td>
    <td align="center" width="54%">
      <img src="assets/metrics_comparison.png" alt="传统 YOLOv8 与 Retinex-Attention YOLOv8 指标对比图" width="100%" /><br/>
      <sub><b>图 6</b> 传统 YOLOv8 与 Retinex-Attention YOLOv8 全指标对比</sub>
    </td>
  </tr>
</table>

### 4.3 模型训练收敛曲线与验证集检测效果

<div align="center">
  <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/results.png" alt="YOLOv8s-CBAM 训练收敛曲线" width="95%" /><br/>
  <sub><b>图 7</b> YOLOv8s-CBAM 训练与验证损失、Precision、Recall、mAP 收敛曲线</sub>
</div>

<br/>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/PR_curve.png" alt="PR 曲线" width="100%" /><br/>
      <sub><b>图 8</b> Precision-Recall (PR) 曲线</sub>
    </td>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/F1_curve.png" alt="F1 曲线" width="100%" /><br/>
      <sub><b>图 9</b> F1-Confidence 曲线</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/confusion_matrix_normalized.png" alt="归一化混淆矩阵" width="100%" /><br/>
      <sub><b>图 10</b> 归一化混淆矩阵</sub>
    </td>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/val_batch0_pred.jpg" alt="验证集预测效果" width="100%" /><br/>
      <sub><b>图 11</b> 验证集多缺陷预测可视化结果</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>展开查看：YOLOv8s 与 YOLOv5s 对比训练曲线与 P/R 曲线</b></summary>
<br/>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov8s.yaml/results.png" alt="YOLOv8s 训练曲线" width="100%" /><br/>
      <sub>YOLOv8s 基线训练曲线</sub>
    </td>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov5s.yaml/results.png" alt="YOLOv5s 训练曲线" width="100%" /><br/>
      <sub>YOLOv5s 对比训练曲线</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/P_curve.png" alt="P 曲线" width="100%" /><br/>
      <sub>YOLOv8s-CBAM Precision-Confidence 曲线</sub>
    </td>
    <td align="center" width="50%">
      <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/R_curve.png" alt="R 曲线" width="100%" /><br/>
      <sub>YOLOv8s-CBAM Recall-Confidence 曲线</sub>
    </td>
  </tr>
</table>
</details>

---

## 五、桌面端交互系统演示（PyQt5 GUI）

系统采用 PyQt5 构建工业暗色系操作界面，支持 **单张图片识别**、**批量文件夹遍历**、**视频流实时检测**、**类别筛选**、**置信度/目标坐标/单帧耗时实时展示** 及 **检测结果表格导出**：

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/ui_single_detect.jpg" alt="单张图片检测界面" width="100%" /><br/>
      <sub><b>图 12</b> 单张图片检测（斑块 <code>patches</code> 定位与坐标统计）</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/ui_batch_detect.jpg" alt="批量文件夹检测界面" width="100%" /><br/>
      <sub><b>图 13</b> 文件夹批量遍历检测（点蚀 <code>pitted_surface</code>，置信度 0.95，耗时 0.02s）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/ui_video_detect.jpg" alt="视频流实时检测界面" width="100%" /><br/>
      <sub><b>图 14</b> 视频流实时检测（划痕 <code>scratches</code> 逐帧追踪与记录）</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/ui_home.jpg" alt="系统初始主界面" width="100%" /><br/>
      <sub><b>图 15</b> 系统初始主界面与功能控制区</sub>
    </td>
  </tr>
</table>

---

## 六、NEU-DET 钢铁表面缺陷数据集

本仓库 `data/NEU-DET/` 完整收录了东北大学热轧带钢表面缺陷数据集（**YOLO 格式**与原始 **Pascal VOC 格式**双套齐备），涵盖 6 种典型表面缺陷（原始分辨率 `200×200`，每类 300 张，共 1,800 张灰度样本）：

<table>
  <tr>
    <td align="center"><img src="code_yolov8/img/crazing_1.jpg" width="120" /><br/><sub><code>crazing</code><br/>裂纹</sub></td>
    <td align="center"><img src="code_yolov8/img/inclusion_117.jpg" width="120" /><br/><sub><code>inclusion</code><br/>夹杂物</sub></td>
    <td align="center"><img src="code_yolov8/img/patches_23.jpg" width="120" /><br/><sub><code>patches</code><br/>斑块</sub></td>
    <td align="center"><img src="code_yolov8/img/pitted_surface_135.jpg" width="120" /><br/><sub><code>pitted_surface</code><br/>表面点蚀</sub></td>
    <td align="center"><img src="code_yolov8/img/rolled-in_scale_145.jpg" width="120" /><br/><sub><code>rolled-in_scale</code><br/>压入氧化皮</sub></td>
    <td align="center"><img src="code_yolov8/img/scratches_122.jpg" width="120" /><br/><sub><code>scratches</code><br/>划痕</sub></td>
  </tr>
</table>

| 编号 | 类别标识 | 中文名称 | 典型视觉特征 | 工业成因 |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `crazing` | 裂纹 | 中心向四周开裂，呈蛛网状或放射状细纹 | 加热与轧制应力作用及氧化皮未及时清理 |
| `1` | `inclusion` | 夹杂物 | 点状、块状或条状不规则非金属杂质 | 轧制过程中非金属夹杂物脱落至钢体表面 |
| `2` | `patches` | 斑块 | 疤痕状或点状不规则黑/黄色斑块 | 加热轧制时与空气反应生成铁化合物并还原残留 |
| `3` | `pitted_surface` | 表面点蚀 | 连续块状或橘皮状局部粗糙凹坑表面 | 氧化铁皮与高温轧辊接触压入后脱落形成 |
| `4` | `rolled-in_scale` | 压入氧化皮 | 鱼鳞状、块状或点状氧化铁皮附着 | 钢材加热除鳞不彻底，氧化皮在轧制中被压入 |
| `5` | `scratches` | 划痕 | 细长条状、方向与深浅不规则，带灰白金属光泽 | 加工与传送过程中机械摩擦或轧件刮伤表面 |

<details>
<summary><b>展开查看：NEU-DET 标注框尺寸与类别分布图</b></summary>
<br/>
<div align="center">
  <img src="code_yolov8/weights/yolov8s-attention-CBAM-2.yaml/labels.jpg" alt="数据集类别与边界框分布" width="75%" /><br/>
  <sub><b>图 16</b> NEU-DET 数据集六类缺陷实例数量、中心点坐标与宽高尺度分布</sub>
</div>
</details>

---

## 七、仓库结构与内置模型权重

```text
Retinex-Attention-YOLOv8-SteelDefect/
├── assets/                                              # README 架构图、对比图表与界面截图
├── code_yolov8/
│   ├── main.py                                          # PyQt5 桌面系统主入口
│   ├── UI.py / UI.ui                                    # PyQt5 界面定义与 Qt Designer 源文件
│   ├── inferer.py                                       # YOLOv8 推理封装引擎
│   ├── Retinex plus.py                                  # 五级自适应 MSR-Retinex 图像增强流水线
│   ├── Strong glare processing.py                       # 强反光抑制实验脚本
│   ├── small detection.py                               # 梯度域视觉注意力微小缺陷检测
│   ├── config_manager.py                                # YAML 配置管理模块
│   ├── config/configs.yaml                              # 运行模式、设备与权重配置
│   ├── ultralytics/                                     # 定制 Ultralytics 源码（含 CBAM/SE/CA/BAM 注意力）
│   │   ├── train.py / val.py / detect.py                # 训练、验证与推理脚本
│   │   └── ultralytics/cfg/datasets/coco_NEU_DET.yaml   # NEU-DET 数据集配置（开箱指向 ../../data/NEU-DET/yolo）
│   └── weights/                                         # 最终训练权重与评估曲线
│       ├── yolov8s-attention-CBAM-2.yaml/weights/best.pt  # 主模型：YOLOv8s + CBAM (21.50 MB)
│       ├── yolov8s.yaml/weights/best.pt                   # 基线模型：YOLOv8s (21.58 MB)
│       └── yolov5s.yaml/weights/best.pt                   # 对比模型：YOLOv5s (13.80 MB)
└── data/
    └── NEU-DET/                                         # 完整 NEU-DET 数据集（54.7 MB）
        ├── yolo/                                        # YOLO 格式（images / labels 的 train & val 划分）
        ├── VOC/                                         # 原始 Pascal VOC 格式（IMAGES + ANNOTATIONS）
        └── test/                                        # 测试样例图像
```

---

## 八、快速开始

### 8.1 克隆仓库与安装环境

```bash
git clone https://github.com/lengker/Retinex-Attention-YOLOv8-SteelDefect.git
cd Retinex-Attention-YOLOv8-SteelDefect/code_yolov8

# 创建并激活虚拟环境（推荐 Python 3.8 - 3.10）
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
# source venv/bin/activate

# 安装依赖（如需 GPU 加速请先按 CUDA 版本安装对应 PyTorch）
pip install -r requirements.txt
```

### 8.2 启动 PyQt5 桌面检测系统

默认配置文件 `code_yolov8/config/configs.yaml` 已指向仓库内置的最终权重 `./weights/yolov8s-attention-CBAM-2.yaml/weights/best.pt`（若无独立显卡可将 `DEVICE` 改为 `'cpu'`）：

```bash
python main.py
```

### 8.3 Python 代码推理与训练复现

```python
import cv2
from inferer import YOLOV8_infer

model = YOLOV8_infer(
    weights="./weights/yolov8s-attention-CBAM-2.yaml/weights/best.pt",
    device=0,        # 无 GPU 时改为 'cpu'
    verbose=False,
)

img = cv2.imread("./img/crazing_1.jpg")
results = model.infer(img, conf_thres=0.4)
print(results)       # [['类别', 置信度, [x1, y1, x2, y2]], ...]
```

```bash
# 训练 YOLOv8s-CBAM（数据路径已通过 coco_NEU_DET.yaml 自动指向 ../../data/NEU-DET/yolo）
cd ultralytics
python train.py \
  --epochs 500 \
  --yaml ultralytics/cfg/models/v8/det_self/yolov8s-attention-CBAM.yaml \
  --cfg ultralytics/cfg/default.yaml \
  --data ultralytics/cfg/datasets/coco_NEU_DET.yaml \
  --batch 16 --workers 4

# 验证评估最终权重
python val.py \
  --data ultralytics/cfg/datasets/coco_NEU_DET.yaml \
  --weight ../weights/yolov8s-attention-CBAM-2.yaml/weights/best.pt
```

---

## 九、参考文献

- **YOLOv8**: Jocher, G., Chaurasia, A., & Qiu, J. *Ultralytics YOLO* (2023).
- **CBAM**: Woo, S., Park, J., Lee, J. Y., & Kweon, I. S. *CBAM: Convolutional Block Attention Module*, ECCV 2018.
- **Multi-Scale Retinex**: Jobson, D. J., Rahman, Z., & Woodell, G. A. *A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes*, IEEE TIP 1997.
- **NEU-DET Dataset**: Song, K., & Yan, Y. *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects*, Applied Surface Science 2013.
