# -*- coding: utf-8 -*-
"""
RTX 5060 Laptop GPU适配 | YOLO-World食品数据集训练（修复Windows多进程报错）
核心修复：所有代码放入if __name__ == '__main__'块
"""
from ultralytics import YOLO
import torch
import os
import glob
import warnings

# ====================== 核心配置（适配你的目录）======================
DATA_YAML_PATH = "D:/yoloworld_food/yoloworld_food/dataset/data.yaml"
SAVE_DIR = "D:/yoloworld_food/yoloworld_food/train_runs"

# ====================== Windows多进程必须的主函数块 ======================
if __name__ == '__main__':
    # 屏蔽CUDA警告
    warnings.filterwarnings("ignore", category=UserWarning)
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 验证GPU环境
    print("🔍 验证GPU环境...")
    assert torch.cuda.is_available(), "❌ 未检测到GPU，请确认安装GPU版PyTorch！"
    print(f"✅ GPU环境正常：{torch.cuda.get_device_name(0)} | CUDA版本：{torch.version.cuda}")

    # 验证数据集路径
    assert os.path.exists(DATA_YAML_PATH), f"❌ 配置文件不存在：{DATA_YAML_PATH}"
    print(f"✅ 数据集配置文件已找到：{DATA_YAML_PATH}")

    # 查找断点文件
    last_checkpoint = None
    if os.path.exists(os.path.join(SAVE_DIR, "yoloworld_food_train")):
        last_files = glob.glob(os.path.join(SAVE_DIR, "yoloworld_food_train/weights/last.pt"))
        if last_files:
            last_checkpoint = last_files[0]
            print(f"✅ 检测到断点文件：{last_checkpoint}，将从该断点续训！")

    # 加载模型
    print("\n📥 加载模型...")
    if last_checkpoint:
        model = YOLO(last_checkpoint)
        print(f"✅ 已加载断点模型：{last_checkpoint}")
    else:
        model = YOLO("yolov8s-worldv2.pt")
        print("✅ 首次训练，加载YOLO-World预训练模型")

    # 训练配置（笔记本5060适配）
    train_config = {
        "data": DATA_YAML_PATH,
        "epochs": 50,
        "imgsz": 640,
        "batch": 4,
        "workers": 0,  # 关键！Windows下设为0，彻底解决多进程报错
        "device": 0,
        "patience": 8,
        "save": True,
        "save_period": 1,
        "project": SAVE_DIR,
        "name": "yoloworld_food_train",
        "val": True,
        "cache": "disk",
        "lr0": 0.005,
        "weight_decay": 0.0005,
        "verbose": True,
        "resume": True if last_checkpoint else False
    }

    # 开始训练
    print("\n🚀 开始训练（支持断点续训）...")
    if last_checkpoint:
        print(f"📌 从第 {model.ckpt.get('epoch', 0)+1} 轮开始续训（总目标50轮）")
    else:
        print("📌 首次训练，从第1轮开始")

    results = model.train(**train_config)

    # 训练完成总结
    print("\n🎉 训练完成！核心信息：")
    print(f"📊 验证集mAP@0.5：{results.results_dict['metrics/mAP50(B)']:.4f}")
    print(f"💾 最优模型：{SAVE_DIR}/yoloworld_food_train/weights/best.pt")
    print(f"💾 最新断点：{SAVE_DIR}/yoloworld_food_train/weights/last.pt")