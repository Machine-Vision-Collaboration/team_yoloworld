# 零食检测 - YOLO-World 在公开数据集上的实现 🚀

## 快速开始

### 1. 数据集下载
数据集未上传至仓库，请从以下链接下载：
[https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo](https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo)

下载后解压到项目根目录，命名为 `dataset`，确保目录结构为：
```
dataset/
├── train
├── val
├── test
└── data.yaml
```
# 🍿 Snack Detection System（零食检测系统）

基于 **YOLO / YOLO-World** 的多类别零食检测与计数系统，实现从数据构建、模型训练到 Web 部署的完整流程。

---

## 📌 项目简介

本项目针对日常场景中的零食识别问题，构建了一个完整的目标检测系统，支持：

* 多类别零食识别（19类）
* 图像上传实时检测
* 数量统计与结果展示
* 模型优化与对比分析

系统采用 **深度学习目标检测模型（YOLO）**，并通过 **负样本增强 + 干扰数据集** 的方式显著降低误检率。

---

## ✨ 主要功能

* 🎯 **多类别检测**：支持 19 类零食识别
* 📊 **实时检测展示**：Web 页面显示检测框 + 置信度
* 🧠 **模型优化机制**：支持模型版本切换（优化前 / 优化后）
* 🚫 **误检抑制**：通过背景负样本降低白墙/空场景误检
* 🔄 **完整训练流程**：支持自定义数据集训练与微调

---

## 📂 项目结构

```
snack_detection/
├── models/
│   ├── best_snack_before_added.pt   # 原始模型（无负样本）
│   ├── best_snack_after_added.pt    # 优化模型（加入干扰数据）
├── runs/                            # 训练输出（已忽略）
├── scripts/                         # 训练 / 评估脚本
├── configs/                         # 数据配置
├── static/                          # 前端资源
├── snack_app.py                     # Flask 后端
├── .gitignore
├── README.md

```

---

### 2. 安装依赖
```bash
pip install ultralytics flask flask-cors openai dashscope python-dotenv pillow
```
## 🧪 数据集说明

### 原始数据集

* 零食图片约 300 张
* 数据增强后约 700 张
* 包含 19 类目标

### 新增数据（本项目优化重点）

1️⃣ **Background（背景负样本）**

* 白墙、空桌面等
* 无目标（空标签）

👉 用于减少“无物体时误检”

---

2️⃣ **Interference（干扰数据）**

* 非目标物体
* 有标注但不属于目标类别

👉 用于提升模型区分能力

---

## 🚀 模型训练策略

本项目采用 **微调（Finetune）策略**：

* 基于已有最佳模型继续训练
* 不重新训练全模型
* 快速收敛，提高效率

训练命令示例：

```bash
python train.py --data configs/data.yaml --model models/best_snack_before_added.pt --epochs 30 --batch 32 --imgsz 640
```

---

### 3. 下载预训练模型
```bash
python -c "from ultralytics import YOLOWorld; YOLOWorld('yolov8s-worldv2.pt')"
```
## 📈 模型对比分析（核心亮点）

| 项目       | 原始模型   | 优化模型        |
| -------- | ------ | ----------- |
| 训练数据     | 仅目标数据  | + 背景 + 干扰数据 |
| 白墙误检     | ❌ 存在   | ✅ 显著减少      |
| 空场景误检    | ❌ 存在   | ✅ 基本消除      |
| 复杂背景     | ⚠️ 易误判 | ✅ 更稳定       |
| mAP50    | ≈0.995 | ≈0.995      |
| mAP50-95 | ≈0.86  | ≈0.868      |

👉 **结论：**
在不降低检测精度的情况下，有效降低误检率，提高模型鲁棒性。

---

## 🌐 Web 使用方法

启动后端：

```bash
python snack_app.py
```

访问：

```
http://localhost:6006
```

功能：

* 上传图片
* 自动检测零食
* 显示类别 + 数量

---

## 🔁 模型切换（推荐）

在 `snack_app.py` 中：

```python
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_snack_before_added.pt')##修改用微调后的旧模型
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_snack_after_added.pt')##修改用微调后的新模型
```

---

### 4. 模型训练
1. 修改 `train.py` 中 `data` 参数，指向本地 `dataset/data.yaml`
2. 运行训练脚本：
```bash
python train.py
```
3. 训练结果默认保存在 `yoloworld_train_results` 目录下

---

### 5. 模型测试与评估
1. 修改 `test.py` 中模型权重路径（指向训练好的 `.pt` 文件）
2. 运行测试脚本：
```bash
python test.py
```
3. 测试结果（混淆矩阵、PR 曲线、检测可视化图）保存在 `yoloworld_test_results` 目录下

## 💡 项目亮点（可写报告/答辩）

1️⃣ 引入负样本（Background）降低误检
2️⃣ 构建干扰数据集提升鲁棒性
3️⃣ 基于已有模型进行微调，提高训练效率
4️⃣ 支持模型版本切换与效果对比
5️⃣ 完整工程流程（训练 + 部署 + 可视化）

---

## 📊 检测效果对比

| 原始模型（误检） | 优化后模型（改进） |
|----------------|----------------|
| ![](assets/old_model_result.png) | ![](assets/new_model_result.png) |

---

## 📌 可改进方向

* 引入更多复杂场景数据
* 使用更大模型（YOLOv8x / YOLO-World增强版）
* 引入多模态（VLM）提升理解能力
* 优化小目标检测效果

---

## 📎 运行环境

* Python 3.8
* PyTorch 2.0
* CUDA 11.8
* GPU: RTX 3090 / 4080

---

## 👨‍💻 作者

智能制造工程课程项目
基于 YOLO 的零食检测系统

---

## 📌 总结一句话（可以写报告）

本项目通过引入背景负样本与干扰数据集，在保持检测精度的前提下显著降低误检率，实现了更加稳定可靠的目标检测系统。

