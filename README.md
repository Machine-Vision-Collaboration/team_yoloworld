# 零食检测 - YOLO-World 在公开数据集上的实现 🚀

## 快速开始

### 1. 数据集下载
数据集未上传至仓库，请从以下链接下载：
[https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo](https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo)

下载后解压到项目根目录，命名为 `dataset`，确保目录结构为：
dataset/├── train/├── val/├── test/└── data.yaml

---

### 2. 安装依赖
```bash
pip install ultralytics flask flask-cors openai dashscope python-dotenv pillow
