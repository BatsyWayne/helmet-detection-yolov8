# YOLOv8 工业安全帽检测与多精度量化部署

基于YOLOv8n的工业安全帽目标检测项目，完整记录从数据集质量分析、迁移学习fine-tune、多精度量化导出到性能基准测试的全流程。项目过程中发现并修复了原始数据集存在的类别分布偏差问题，并系统性地比较了不同量化方案在不同硬件上的实际表现。

---

## 目录

- [项目背景](#项目背景)
- [环境配置](#环境配置)
- [数据集](#数据集)
- [模型训练](#模型训练)
- [模型量化与导出](#模型量化与导出)
- [性能基准测试](#性能基准测试)
- [检测结果可视化](#检测结果可视化)
- [项目结论](#项目结论)
- [推理部署](#推理部署)
- [文件结构](#文件结构)
- [复现步骤](#复现步骤)
- [参考](#参考)

---

## 项目背景

工厂安全监控摄像头需要在算力受限的边缘设备上实时判断工人是否佩戴安全帽，这类场景对模型的推理速度和存储占用都有严格限制。量化部署是降低推理成本的主要技术路径。

本项目以安全帽颜色分类检测为具体任务，目标有三：其一，对YOLOv8n进行迁移学习fine-tune；其二，系统探索不同量化方案（ONNX INT8动态量化、TensorRT FP16）对模型体积、精度、推理速度的影响；其三，记录实验过程中发现的数据集类别分布偏差问题及其修复过程。

---

## 环境配置

### 硬件环境

|组件|配置|
|---|---|
|CPU|AMD Ryzen AI 9 365（20核）|
|GPU|NVIDIA GeForce RTX 5070 Laptop GPU（8151MiB）|
|RAM|32GB|
|系统|Windows 11|

### 软件环境

```
Python          3.11.15
PyTorch         2.11.0+cu128
CUDA            12.8
cuDNN           9.23
ultralytics     8.4.75
onnxruntime     1.27.0
onnx            1.22.0
tensorrt        11.1.0.106
nvidia-modelopt 0.44+
```

### 安装步骤

```bash
# 在G盘创建conda环境，避免占用C盘
conda create --prefix G:\envs\yolo_project python=3.11 -y
conda activate G:\envs\yolo_project

# 安装ultralytics后替换为CUDA版PyTorch
pip install ultralytics
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# TensorRT相关
pip install tensorrt
pip install "nvidia-modelopt[onnx]"

# 验证
yolo checks
```

Windows环境下训练时需设置`workers=0`，否则会触发多进程页面文件不足的报错。训练建议将conda环境和数据集放在非系统盘。

---

## 数据集

### 基本信息

数据集来自 [Roboflow Universe — Hard Helmet Detect v4](https://universe.roboflow.com/helmetdetect-tkqnc/hard-helmet-detect-v4)，版本v3，共9,812张图片，4个类别：helmet_blue、helmet_white、helmet_yellow、no_hard_hat。

标注格式为YOLOv8标准格式：每张图片对应一个同名`.txt`文件，每行记录一个目标：

```
class_id  cx  cy  width  height
```

坐标均为相对于图片宽高的归一化值（0~1）。图片与标注通过文件名一一对应，移动时必须同步处理，否则标注关系会错乱。

### 问题发现：类别分布偏差

V1训练完成后，验证集结果显示helmet_yellow的mAP50为0，其余三类均超过94%。对数据集各split的标注分布进行统计后，原因立即显现：

|类别|train|valid|test|
|---|---|---|---|
|helmet_blue|2,874 (39.7%)|156 (9.9%)|0 (0.0%)|
|helmet_white|2,016 (27.9%)|153 (9.7%)|291 (28.9%)|
|helmet_yellow|0 (0.0%)|920 (58.6%)|561 (55.8%)|
|no_hard_hat|2,346 (32.4%)|341 (21.7%)|154 (15.3%)|

helmet_yellow的全部样本集中在valid和test中，训练集里一张都没有。这是数据集制作者人工分配数据时产生的失误，不是随机split的小概率偏差。模型从未在训练中见过这个类别，mAP为0是必然结果。

这一问题在V1训练曲线中也有体现：验证集loss从第20轮开始持续上升，mAP50在第10轮后震荡下滑——典型的过拟合表现，根本原因是训练集类别不完整，模型对验证集的泛化能力不足。

![V1训练曲线 — 验证集loss从第20轮后持续上升，出现过拟合](assets/v1_results.png)

### 修复：重新随机分配Split

由于图片和label必须同步移动，使用脚本将所有图片收集后重新随机分配（见`resplit.py`），按7:2:1比例输出到`helmet_v2`目录，原始数据集保留不变。

修复后的分布如下：

|类别|train|valid|test|
|---|---|---|---|
|helmet_blue|2,120 (30.9%)|606 (30.9%)|304 (31.0%)|
|helmet_white|1,718 (25.0%)|481 (24.5%)|261 (26.6%)|
|helmet_yellow|1,049 (15.3%)|292 (14.9%)|140 (14.3%)|
|no_hard_hat|1,981 (28.8%)|583 (29.7%)|277 (28.2%)|

四个类别在三个split中的比例高度一致，类别偏差消除。

![V1 vs V2 各split标注分布对比](assets/label_distribution.png)

拿到任何数据集后，在训练前统计各类别在各split中的分布是一个应该固化的习惯，类别分布偏差在公开数据集中并不罕见。

---

## 模型训练

### 模型选型

选用YOLOv8n（nano）作为基础模型。安全帽检测类别少、目标特征明显，nano版本301万参数与约7,000张训练图的数据规模匹配，更大的模型反而更容易过拟合。此外，nano推理速度快，量化前后的速度差异更容易被准确测量，符合本项目的实验目标。

模型在推理时经过Layer Fusion，相邻的Conv+BN+激活函数层合并为单层，层数从训练时的130层减少到73层，参数量从3,011,628降至3,006,428（BN参数被吸收进Conv权重）。

训练以COCO预训练权重为起点（`yolov8n.pt`），迁移学习将通用视觉特征迁移到安全帽检测任务，319/355个层的权重直接沿用，仅检测头因类别数从80变为4而重新初始化。

### 训练配置

两次训练（V1和V2）使用完全相同的超参数，仅数据集路径不同，以保证对照实验的有效性：

```bash
yolo detect train \
  data=<data.yaml路径> \
  model=yolov8n.pt \
  epochs=50 imgsz=640 batch=8 \
  project=<输出路径> workers=0
```

优化器由ultralytics自动选择为AdamW（lr=0.00125，momentum=0.9）。前40轮开启Mosaic数据增强（4张图拼为一张640×640），最后10轮关闭（`close_mosaic=10`），让模型在真实尺度下做最终精调。

训练过程中出现多次`box_loss=inf`，集中在第34、47、49轮。原因是AMP（自动混合精度）在处理close_mosaic关闭后出现的单目标小框时数值溢出。ultralytics内置自动恢复机制会跳过这些batch继续训练，best.pt保存的始终是历史最高mAP对应的权重，不影响最终结果。

### 结果对比

|指标|V1（有偏差数据集）|V2（修复后数据集）|
|---|---|---|
|整体mAP50|0.733|0.995|
|helmet_yellow mAP50|0|0.995|
|helmet_blue mAP50|0.994|0.995|
|helmet_white mAP50|0.948|0.995|
|no_hard_hat mAP50|0.992|0.995|
|val loss趋势|第20轮后持续上升|全程下降|
|训练耗时|约2.15小时|约1.72小时|

V2的训练曲线验证了修复效果：验证集loss全程稳定下降，mAP50从第5轮快速上升至0.99+后平稳收敛，无过拟合。

![V2训练曲线 — 验证集loss全程下降，稳定收敛](assets/v2_results.png)

混淆矩阵显示四个目标类别之间几乎没有互相误判，对角线全部接近1.0。

![V2归一化混淆矩阵 — 四类目标对角线均接近1.0](assets/confusion_matrix_normalized.png)

---

## 模型量化与导出

### 方案一：ONNX INT8动态量化（CPU部署）

首先尝试ultralytics内置的静态量化（`model.export(format="onnx", int8=True)`），该方案在ultralytics 8.4.75与onnxruntime 1.27.0的组合下出现兼容性问题，量化后模型推理结果全部为0，判断为校准过程未能正确完成，放弃该路径。

改用onnxruntime的动态量化接口，该方案只压缩模型权重（FP32→INT8），无需校准数据：

```python
# 第一步：导出FP32 ONNX
model = YOLO("best.pt")
model.export(format="onnx", imgsz=640, simplify=True)

# 第二步：INT8动态量化
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("best.onnx", "best_int8_v2.onnx", weight_type=QuantType.QInt8)
```

量化结果：模型体积从11.7MB压缩至3.2MB（压缩3.7x），精度损失0.00%（mAP50维持0.9950）。

静态量化与动态量化的核心区别在于：静态量化同时压缩权重和激活值，需要校准数据，精度损失更小，速度收益更大；动态量化只压缩权重，无需校准，激活值在推理时仍以FP32计算，量化参数动态确定，兼容性更好。

### 方案二：TensorRT FP16（GPU部署）

NVIDIA GPU具有专用的Tensor Core，原生支持FP16矩阵运算，TensorRT是在NVIDIA GPU上做推理优化的标准工具。FP16将权重和激活值从32位降至16位，在Tensor Core上无需转换可直接计算，与动态量化需要反量化的机制有本质区别。

```bash
yolo export model=best.pt format=engine half=True data=data.yaml imgsz=640
```

导出过程由modelopt将225/231个节点（97.4%）转换为FP16，6个数值范围超出FP16表示范围的节点保留FP32混合精度，TensorRT编译优化引擎约需28秒。输出`best.engine`文件大小7.6MB。

---

## 性能基准测试

### 测试方法

GPU推理使用ultralytics直接推理单张图片（预热10次后运行200次取均值），CPU推理使用onnxruntime session直接调用（随机张量输入，排除数据加载和后处理开销）。两种测试路径不同，GPU与CPU的绝对数字不直接可比，但同一硬件平台内的对比是有效的。

### 完整结果

|硬件|精度/格式|推理延迟|模型体积|mAP50|
|---|---|---|---|---|
|GPU（RTX 5070）|FP32 PyTorch|9.24ms|6.3MB|0.995|
|GPU（RTX 5070）|FP16 TensorRT|6.98ms|7.6MB|0.995|
|CPU（Ryzen AI 9）|FP32 ONNX|26.4ms|11.7MB|0.995|
|CPU（Ryzen AI 9）|INT8 ONNX动态量化|241.9ms|3.2MB|0.995|

GPU FP16比FP32快1.32x，与Tensor Core对FP16的硬件加速直接对应。

CPU INT8反而比FP32慢约9倍，与预期相反。原因在于动态量化的工作机制：权重以INT8存储，但每次矩阵运算前需要先将INT8反量化回FP32参与计算。这个反量化步骤本身有开销。如果目标硬件具有专用INT8计算单元（如Intel VNNI指令集CPU、ARM Cortex-A55、移动端NPU），INT8可以绕过反量化直接在整数计算单元上执行，速度提升才能体现。AMD Ryzen AI 9 365的AI加速单元在onnxruntime 1.27.0下对INT8路径的支持有限，反量化开销超过了压缩带来的计算收益。

CPU INT8动态量化的实际收益因此集中在模型存储和传输上（体积压缩3.7x，精度零损失），而非推理加速。这也说明量化方案的选择必须与目标硬件特性匹配，不存在普适的"量化就能加速"的结论。

---

## 检测结果可视化

以下为V2模型（best.pt，conf=0.25）在测试集上的检测示例，四个类别置信度均达到1.00：

![helmet_white检测结果，置信度1.00](assets/detections/detection_helmet_white.jpg) ![helmet_yellow检测结果，置信度1.00](assets/detections/detection_helmet_yellow.jpg) ![helmet_blue检测结果，置信度1.00](assets/detections/detection_helmet_blue.jpg)

验证集批次预测图（ultralytics自动生成）：

![验证集批次预测图](assets/val_batch0_pred.jpg)

---

## 项目结论

本项目的核心发现有两点。

第一，数据集质量是模型性能的决定性因素。原始数据集helmet_yellow类别在训练集占比0%，导致该类别mAP为0，整体mAP仅0.733，验证集出现明显过拟合。修复类别分布后，整体mAP提升至0.995，过拟合消除。在训练前统计各类别的split分布是一个应当固化的工程习惯。

第二，量化收益高度依赖目标硬件。TensorRT FP16在RTX 5070 Laptop上实现了1.32x加速，体现了GPU Tensor Core对FP16的硬件支持；ONNX INT8动态量化在体积上压缩3.7x、精度损失为零，但在缺乏INT8专用指令的CPU上推理反而变慢。选择量化方案时，目标硬件的计算单元特性是第一考量因素。

|实验|mAP50|模型体积|推理延迟|备注|
|---|---|---|---|---|
|V1 FP32（有偏差数据集）|0.733|6.3MB|—|helmet_yellow mAP=0|
|V2 FP32 PyTorch（GPU）|0.995|6.3MB|9.24ms|基准|
|V2 FP16 TensorRT（GPU）|0.995|7.6MB|6.98ms|1.32x加速|
|V2 FP32 ONNX（CPU）|0.995|11.7MB|26.4ms|基准|
|V2 INT8 ONNX动态量化（CPU）|0.995|3.2MB|241.9ms|体积↓72.6%，速度↓|

---

## 推理部署

基于 FastAPI + ONNX Runtime 将训练好的模型封装为 HTTP 推理服务，提供中文 Web 界面和 Docker 容器化部署方案。在上面的量化实验中，TensorRT FP16 适用于 NVIDIA GPU 服务器，INT8 动态量化适用于存储受限的边缘设备；本服务面向无 GPU 的通用环境，选用 `best.onnx`（FP32）以获得最佳兼容性——benchmark 结果显示 INT8 在当前 CPU 上因反量化开销反而更慢，FP32 是此场景下的合理选择。

![Web检测界面](assets/demo_ui.png)

### 本地启动

```bash
cd deploy
pip install -r requirements.txt
copy helmet_v2\runs\train1-2\weights\best.onnx deploy\
uvicorn app:app --reload
```

访问 `http://localhost:8000` 打开检测界面，上传图片即可获得检测结果、置信度和标注图。`/docs` 为 Swagger API 文档。

### Docker 部署

```bash
cd deploy
docker build -t helmet-detect .
docker run -p 8000:8000 helmet-detect
```

> Dockerfile 已提供但未在本地验证，build 流程基于标准 `python:3.11-slim` 镜像。

### 接口说明

| 路由 | 方法 | 说明 |
|---|---|---|
| `/` | GET | Web 检测界面 |
| `/detect` | POST | 上传图片，返回检测结果 JSON + base64 标注图 |
| `/health` | GET | 健康检查 |

---

## 文件结构

```
G:/projects/
├── helmet/                         # V1数据集（原始，有分布偏差）
│   ├── train/ valid/ test/
│   └── data.yaml
│
├── helmet_v2/                      # V2数据集（随机重新分配split）
│   ├── train/ valid/ test/
│   ├── data.yaml
│   └── runs/train1-2/
│       ├── weights/
│       │   ├── best.pt             # FP32 PyTorch权重
│       │   ├── best.onnx           # FP32 ONNX
│       │   ├── best_int8_v2.onnx   # INT8动态量化ONNX
│       │   └── best.engine         # FP16 TensorRT引擎
│       ├── results.png             # 训练曲线
│       ├── results.csv             # 逐轮训练指标
│       ├── confusion_matrix_normalized.png
│       └── args.yaml               # 完整训练参数记录
│
├── assets/
│   ├── label_distribution.png     # V1 vs V2 标注分布对比
│   └── detections/                # 检测结果可视化
│
├── deploy/                         # FastAPI推理服务
│   ├── app.py                      # 服务主程序
│   ├── index.html                  # Web检测界面
│   ├── requirements.txt            # 服务依赖
│   └── Dockerfile                  # 容器镜像定义
│
├── resplit.py                      # 重新随机分配split
├── label_stats.py                  # 统计各split的标注分布
├── label_viz.py                    # 可视化标注分布
├── quantize_v2.py                  # 导出FP32 ONNX并执行INT8动态量化
├── benchmark.py                    # FP32 vs INT8 精度与端到端延迟对比
├── speed_test.py                   # 纯onnxruntime推理延迟测试（CPU）
├── gpu_benchmark.py                # GPU FP32 vs FP16 TensorRT速度对比
└── visualize.py                    # 测试集检测结果可视化
```

---

## 复现步骤

```bash
# 1. 环境配置
conda create --prefix G:\envs\yolo_project python=3.11 -y
conda activate G:\envs\yolo_project
pip install ultralytics tensorrt "nvidia-modelopt[onnx]"
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. 下载数据集
# 从 https://universe.roboflow.com/helmetdetect-tkqnc/hard-helmet-detect-v4/dataset/3
# 下载YOLOv8格式，解压至G:/projects/helmet/，修改data.yaml中路径为绝对路径

# 3. 检查标注分布（建议在训练前执行）
python label_stats.py

# 4. 重新分配split
python resplit.py

# 5. 训练
yolo detect train data=G:/projects/helmet_v2/data.yaml model=yolov8n.pt \
  epochs=50 imgsz=640 batch=8 project=G:/projects/helmet_v2/runs workers=0

# 6. 导出量化模型
python quantize_v2.py   # ONNX INT8动态量化
yolo export model=best.pt format=engine half=True data=data.yaml imgsz=640  # TensorRT FP16

# 7. 基准测试
python speed_test.py
python gpu_benchmark.py

# 8. 可视化
python visualize.py
```

---

## 参考

- [Ultralytics YOLOv8 文档](https://docs.ultralytics.com)
- [数据集：Hard Helmet Detect v4 — Roboflow Universe](https://universe.roboflow.com/helmetdetect-tkqnc/hard-helmet-detect-v4)
- [ONNX Runtime量化文档](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [TensorRT文档](https://docs.nvidia.com/deeplearning/tensorrt/latest/)

---

_项目完成于2026年6月 | NTU EEE MSc | RTX 5070 Laptop + Ryzen AI 9 365_