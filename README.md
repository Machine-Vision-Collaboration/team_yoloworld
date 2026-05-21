# Snack Detection System（零食识别与轻量 VLM 场景理解系统）

本项目是一个基于 **YOLO / YOLO-World** 的零食识别检测系统，完成了从数据集构建、模型训练与微调、误检抑制，到 Web 前端部署和轻量多模态描述生成的完整流程。项目目标不是单纯调用现成模型，而是在课程机器视觉实践中，围绕“零食检测”这一具体场景，验证 YOLO-World 在开放词汇检测和多模态融合中的应用价值。

---

## 1. 项目简介

系统面向日常桌面零食识别场景，支持用户上传图片或调用摄像头采集图像，自动完成目标检测、商品计数、价格统计和结果可视化。

在基础零食识别之外，项目进一步引入了 **双模型分支结构**：

- **零食检测分支**：使用经过微调的零食检测模型，只负责识别目标零食类别，并在前端显示检测框、商品名称、数量和价格。
- **YOLO-World 场景理解分支**：使用 YOLO-World 预训练模型识别桌子、杯子、手机、书本、瓶子等常见物体，只用于补充场景语义描述，不参与前端检测框显示。
- **轻量 VLM 描述生成模块**：结合零食检测结果、检测框位置和 YOLO-World 场景检测结果，生成中文自然语言描述，例如“画面中可能存在桌子，画面右下方有一个薯片”。

这种设计既发挥了 YOLO-World 的开放词汇检测能力，又避免前端显示过多无关物体，保证系统主体仍然聚焦于“零食检测与结算”。

---

## 2. 当前功能

系统目前已经实现以下功能：

- 多类别零食检测，支持 19 类零食目标识别。
- 图片上传检测与摄像头拍照检测。
- 前端显示零食检测框、类别、单价、数量和合计金额。
- 支持购物清单增减和确认结算。
- 支持模型版本切换，可对比原始模型和加入负样本后的优化模型。
- 引入背景负样本和干扰数据集，降低白墙、空桌面、非目标物体导致的误检。
- 接入 YOLO-World 预训练模型，用于识别常见场景物体。
- 实现轻量 VLM 输出，将“检测类别 + 检测框位置 + 场景物体”转化为中文描述。
- 保留 DeepSeek / DashScope 接口配置，支持后续自然语言交互扩展。

---

## 3. 技术路线

本项目整体流程如下：

```text
图像输入
  ↓
零食检测模型 best_snack_after_added.pt
  ↓
输出零食类别、位置、置信度
  ↓
前端绘制零食框、生成购物清单
```

同时引入 YOLO-World 场景分支：

```text
图像输入
  ↓
YOLO-World 预训练模型 yolov8s-worldv2.pt
  ↓
识别 table / cup / bottle / phone / book 等常见物体
  ↓
仅用于生成场景描述，不在前端绘制这些检测框
```

最终在后处理层进行融合：

```text
零食检测结果 + 场景检测结果 + 检测框空间位置
  ↓
轻量 VLM 描述生成
  ↓
输出“识别到哪些商品、位于画面什么位置、画面中可能有什么背景物体”
```

---

## 4. 项目结构

```text
snack_detection/
├── assets/
│   ├── old_model_result.png              # 原始模型效果图
│   └── new_model_result.png              # 优化模型效果图
├── configs/
│   ├── snack_prices.json                 # 商品价格与显示信息配置
│   └── data.yaml                         # 数据集配置文件
├── models/
│   ├── best_snack_before_added.pt        # 原始零食模型
│   ├── best_snack_after_added.pt         # 加入负样本和干扰数据后的优化模型
│   └── yolov8s-worldv2.pt                # YOLO-World 预训练模型
├── scripts/
│   ├── train.py                          # 模型训练脚本
│   └── evaluate.py                       # 模型评估脚本
├── static/
│   ├── index.html                        # 前端页面
│   ├── app.js                            # 前端交互逻辑
│   └── style.css                         # 页面样式
├── uploads/                              # 用户上传图片缓存，运行后自动生成
├── .env                                  # API Key 配置文件，本地创建，不上传仓库
├── requirements.txt                      # Python 依赖
├── snack_app.py                          # Flask 后端主程序
└── README.md
```

---

## 5. 环境配置

### 5.1 创建虚拟环境

Windows 示例：

```bash
python -m venv venv
venv\Scripts\activate
```

### 5.2 安装依赖

CPU 环境可使用：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics flask flask-cors openai dashscope python-dotenv pillow opencv-python requests -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120
```

如果已经整理好 `requirements.txt`，也可以执行：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120
```

---

## 6. 模型文件准备

### 6.1 零食检测模型

将训练好的模型放在：

```text
models/best_snack_after_added.pt
```

如果需要对比原始模型，可同时保留：

```text
models/best_snack_before_added.pt
```

在 `snack_app.py` 中通过如下代码切换模型：

```python
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_snack_after_added.pt")
```

### 6.2 YOLO-World 预训练模型

本项目使用：

```text
yolov8s-worldv2.pt
```

建议手动下载后放到：

```text
models/yolov8s-worldv2.pt
```

代码中推荐使用本地路径加载：

```python
world_model = YOLOWorld(
    os.path.join(BASE_DIR, "models", "yolov8s-worldv2.pt")
)
```

这样可以避免每次启动时重新联网下载。

---

## 7. `.env` 配置

`.env` 文件放在项目根目录，与 `snack_app.py` 同级：

```text
E:\yolo_code\.env
```

内容示例：

```env
DEEPSEEK_API_KEY=你的deepseek_key
DASHSCOPE_API_KEY=你的阿里百炼key
```

如果只是运行 YOLO 检测和轻量 VLM 描述生成，可以暂时不填写 API Key。缺少 Key 时，系统会提示警告，但不影响基础检测功能。

---

## 8. 运行方法

启动后端：

```bash
python snack_app.py
```

浏览器访问：

```text
http://127.0.0.1:6006
```

页面功能包括：

- 选择文件上传检测。
- 打开摄像头采集图像。
- 自动显示检测框和购物清单。
- 在右侧 AI 助手区域显示检测总结与场景描述。
- 前端只显示零食检测框，不显示 YOLO-World 检测到的桌子、杯子、手机等常见物体。

---

## 9. 数据集与训练策略

### 9.1 原始数据集

原始数据来源于 Roboflow 公开数据集：

```text
https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo
```

下载后建议整理为：

```text
dataset/
├── train/
├── val/
├── test/
└── data.yaml
```

### 9.2 新增负样本与干扰数据

为了降低误检，本项目补充了两类数据：

第一类是 **Background 背景负样本**，包括白墙、空桌面等没有目标零食的图像，对应空标签文件。它的作用是让模型学会“没有零食时不要强行检测”。

第二类是 **Interference 干扰数据**，包括非目标物体或容易被误判为零食的物体。它的作用是提升模型对复杂桌面场景和相似物体的区分能力。

### 9.3 微调策略

项目采用基于已有最佳模型继续微调的方式：

```bash
python scripts/train.py --data configs/data.yaml --model models/best_snack_before_added.pt --epochs 30 --batch 32 --imgsz 640
```

这种方式不需要从头训练，能够在已有检测能力基础上快速适应新增负样本和干扰数据。

---

## 10. 模型效果对比

| 对比项目 | 原始模型 | 优化模型 |
|---|---|---|
| 训练数据 | 仅目标零食数据 | 目标数据 + 背景负样本 + 干扰数据 |
| 白墙误检 | 存在 | 明显减少 |
| 空场景误检 | 存在 | 基本消除 |
| 复杂背景稳定性 | 容易误判 | 更稳定 |
| mAP50 | 约 0.995 | 约 0.995 |
| mAP50-95 | 约 0.86 | 约 0.868 |

结论：加入负样本和干扰数据后，模型在保持原有检测精度的基础上，明显降低了空场景和复杂背景下的误检率，整体鲁棒性更好。

---

## 11. 多模态融合设计

本项目中的多模态融合不是简单调用外部视觉大模型，而是通过检测结果后处理实现轻量级视觉-语言融合。

具体来说，系统首先使用零食模型输出：

```text
类别、置信度、检测框坐标
```

然后根据检测框中心点判断目标在图像中的空间位置：

```text
左上、上方中间、右下、画面中央等
```

同时，YOLO-World 场景分支会识别常见物体，例如：

```text
table、desk、cup、bottle、phone、book、laptop
```

最后将这些信息组合成中文自然语言描述：

```text
识别到 2 件商品，分别是：八宝粥1件、薯片1件，总价约 7.1 元。
YOLO-World 同时检测到画面中可能存在：table、bottle。
从空间位置看，画面上方中间有一个八宝粥；画面下方右侧有一个薯片。
```

这种设计的优点是可解释、可控、运行成本低，并且能够体现 YOLO-World 的开放词汇检测能力。

---

## 12. 项目亮点

本项目的主要亮点包括：

1. 完成了从数据集、训练、评估到 Web 部署的完整机器视觉项目流程。
2. 针对实际误检问题引入背景负样本，而不是只追求单一测试集 mAP。
3. 构建干扰数据集，增强模型在复杂桌面环境中的鲁棒性。
4. 采用已有最佳模型继续微调，提高训练效率。
5. 通过双模型分支发挥 YOLO-World 的开放词汇能力，同时保证前端显示目标聚焦。
6. 实现轻量 VLM 描述生成，将检测结果转化为自然语言解释。
7. 前端支持图片上传、摄像头采集、购物清单、价格统计和 AI 助手显示，具备完整工程展示效果。

---
## 📊 检测效果对比

| 原始模型（误检） | 优化后模型（改进） |
|----------------|----------------|
| ![](assets/old_model_result.png) | ![](assets/new_model_result.png) |

---

## 13. 可继续改进方向

后续可以继续优化以下方向：

- 增加更多真实桌面、多光照、多角度、多遮挡场景数据。
- 对易混淆类别进行单独误检分析，例如罐装饮品、袋装零食、盒装零食之间的混淆。
- 增加小目标样本，提升远距离或小尺寸零食检测效果。
- 将 YOLO-World 场景检测结果进一步用于“桌面区域关系判断”，输出“桌子上方/桌面左侧”等更自然描述。
- 对模型推理进行轻量化部署优化，例如 FP16、ONNX 导出或更小模型版本。
- 将 DeepSeek / DashScope 用于自然语言筛选，例如“只保留饮料”“把薯片去掉”“这些一共多少钱”。

---

## 14. 一句话总结

本项目基于 YOLO / YOLO-World 构建了一个零食识别检测系统，通过负样本增强和干扰数据集降低误检，并进一步结合 YOLO-World 开放词汇检测与检测框空间位置分析，实现了面向前端展示的轻量级多模态场景描述。
