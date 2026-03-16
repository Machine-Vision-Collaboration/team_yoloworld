# 零食检测 - YOLO-World 在公开数据集上的实现 🚀

## 快速开始

### 1. 数据集下载
数据集未上传至仓库，请从以下链接下载：
[https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo](https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo)

下载后解压到项目根目录，命名为 `dataset`，确保目录结构为：
dataset/
├── train
├── val
├── test
└── data.yaml

---

### 2. 安装依赖
```bash
pip install ultralytics flask flask-cors openai dashscope python-dotenv pillow

我帮你把格式彻底改对，让每一步都像「1. 数据集下载」那样独立成块，你直接复制下面的完整内容替换即可：

---

### 3. 下载预训练模型
```bash
python -c "from ultralytics import YOLOWorld; YOLOWorld('yolov8s-worldv2.pt')"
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
