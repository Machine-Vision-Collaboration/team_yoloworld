#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
零食识别模型训练脚本 (YOLO-World)
- 数据路径：/root/autodl-tmp/datasets/data.yaml
- 保存路径：/root/autodl-tmp/snack_detection/runs/detect
- 功能：自动顺序编号，防止覆盖旧模型
"""

import os
import argparse
import re
from ultralytics import YOLOWorld

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO-World for Snack Detection")
    
    # 【固定】数据集 yaml 绝对路径
    parser.add_argument("--data", type=str, default="/root/autodl-tmp/datasets/data.yaml", help="数据集 yaml 绝对路径")
    
    # 【固定】预训练模型路径
    parser.add_argument("--model", type=str, default="/root/autodl-tmp/snack_detection/models/yolov8s-worldv2.pt", help="预训练模型路径")
    
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch", type=int, default=32, help="批次大小")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--device", type=str, default="0", help="GPU 设备 ID")
    parser.add_argument("--workers", type=int, default=8, help="数据加载线程数")
    
    # 【固定】项目保存根路径 (保存在当前项目目录下)
    parser.add_argument("--project", type=str, default="/root/autodl-tmp/snack_detection/runs/detect", help="训练结果保存根目录")
    
    # 基础名称前缀，脚本会自动添加 _01, _02 等后缀
    parser.add_argument("--name_base", type=str, default="snack_final", help="实验名称基础前缀")
    
    parser.add_argument("--optimizer", type=str, default="auto", help="优化器")
    parser.add_argument("--close_mosaic", type=int, default=10, help="最后 N 轮关闭 mosaic")
    parser.add_argument("--patience", type=int, default=20, help="早停耐心值")
    parser.add_argument("--cache", type=bool, default=False, help="是否缓存图像到内存 (显存够大可开True加速)")
    
    return parser.parse_args()

def get_next_run_index(project, base_name):
    """
    自动获取下一个可用的运行序号。
    匹配模式: base_name_01, base_name_02, ...
    """
    if not os.path.exists(project):
        os.makedirs(project, exist_ok=True)
        return 1
    
    existing_names = os.listdir(project)
    max_index = 0
    
    # 正则表达式匹配：base_name_数字
    # 转义 base_name 中的特殊字符以防正则报错
    safe_base = re.escape(base_name)
    pattern = re.compile(rf"^{safe_base}_(\d+)$")
    
    for name in existing_names:
        match = pattern.match(name)
        if match:
            index = int(match.group(1))
            if index > max_index:
                max_index = index
                
    return max_index + 1

def main():
    args = parse_args()

    # 1. 检查数据集文件
    if not os.path.exists(args.data):
        print(f"❌ 错误: 数据集配置文件不存在: {args.data}")
        print("💡 请确认文件是否存在于 /root/autodl-tmp/datasets/data.yaml")
        return

    # 2. 检查预训练模型
    if not os.path.exists(args.model):
        print(f"❌ 错误: 预训练模型不存在: {args.model}")
        print("💡 请确认文件是否存在于 /root/autodl-tmp/snack_detection/models/yolov8s-worldv2.pt")
        return

    # 3. 生成带顺序编号的运行名称
    next_index = get_next_run_index(args.project, args.name_base)
    run_name = f"{args.name_base}_{next_index:02d}"  # 格式化为 01, 02, 03...
    
    save_path = os.path.join(args.project, run_name)
    
    print(f"🆔 [自动编号] 本次训练命名为: {run_name}")
    print(f"📂 [保存路径] 结果将保存至: {save_path}")
    print(f"------------------------------------------------")
    print(f"🚀 开始训练配置:")
    print(f"   数据集 : {args.data}")
    print(f"   模型   : {os.path.basename(args.model)}")
    print(f"   轮数   : {args.epochs}")
    print(f"   批次   : {args.batch}")
    print(f"   图像尺寸: {args.imgsz}")
    print(f"   设备   : GPU {args.device}")
    print(f"------------------------------------------------")
    
    # 加载模型
    try:
        model = YOLOWorld(args.model)
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    try:
        # 开始训练
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            optimizer=args.optimizer,
            close_mosaic=args.close_mosaic,
            patience=args.patience,
            project=args.project,
            name=run_name,      # 使用生成的唯一名称
            exist_ok=True,      # 允许存在（因为名字肯定唯一）
            verbose=True,
            plots=True,
            cache=args.cache
        )

        print(f"\n✅ 训练完成！")
        print(f"📂 完整结果目录: {results.save_dir}")
        
        best_model_path = os.path.join(results.save_dir, 'weights', 'best.pt')
        last_model_path = os.path.join(results.save_dir, 'weights', 'last.pt')
        
        if os.path.exists(best_model_path):
            print(f"🏆 最佳权重已保存: {best_model_path}")
            print(f"💡 评估命令:")
            print(f"   python scripts/evaluate.py --model {best_model_path}")
            print(f"💡 更新后端命令 (示例):")
            print(f"   cp {best_model_path} /root/autodl-tmp/snack_detection/models/best_snack.pt")
        else:
            print("⚠️ 未找到 best.pt，可能训练被中断或出错。")

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断训练 (Ctrl+C)。已保存当前进度。")
    except Exception as e:
        print(f"\n❌ 训练过程中发生严重错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
