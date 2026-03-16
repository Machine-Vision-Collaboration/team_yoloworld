零食检测 - YOLO-World 在公开数据集上的实现
🚀 快速开始
1. 数据集下载链接
https://universe.roboflow.com/foodtrackerdataset/food-tracker-yolo
2. 安装依赖
pip install ultralytics flask flask-cors openai dashscope python-dotenv pillow
3. 下载预训练模型
python -c "from ultralytics import YOLOWorld; YOLOWorld('yolov8s-worldv2.pt')"
4. 模型训练
修改 train.py 中的 data 参数指向本地 dataset/data.yaml，然后运行：
python train.py
训练结果保存在yoloworld_train_results中
6. 模型测试与评估
修改 test.py 中的模型路径，然后运行：
python test.py
测试结果保存在yoloworld_test_results中
