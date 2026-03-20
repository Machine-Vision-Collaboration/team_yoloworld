cat > /root/autodl-tmp/snack_detection/scripts/evaluate.py << 'EOF'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型评估脚本 - 适配新数据集
"""
import os
import argparse
from ultralytics import YOLOWorld

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLO-World Model")
    parser.add_argument("--model", type=str, required=True, help="训练好的 .pt 模型路径")
    # 【修改点 2】更新默认验证集路径
    parser.add_argument("--data", type=str, default="/root/autodl-tmp/datasets/Snack-yolo-new/data.yaml", help="数据集 yaml 路径")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="评估哪个集合")
    parser.add_argument("--device", type=str, default="0", help="GPU 设备 ID")
    return parser.parse_args()

def main():
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"❌ 错误: 模型文件不存在: {args.model}")
        return
    
    if not os.path.exists(args.data):
        print(f"⚠️ 警告: 数据集配置不存在: {args.data}，将仅进行推理测试而不计算 mAP")
        # 如果没有 data.yaml，只能做单图推理，不能做批量评估
        # 这里为了简化，如果 data 不存在，我们强制要求用户必须提供有效的 data 才能评估
        # 或者你可以注释掉下面的 return 尝试直接推理，但通常评估需要 data.yaml 知道类别
        pass 

    print(f"🧪 开始评估模型...")
    print(f"   模型: {args.model}")
    print(f"   数据集: {args.data}")
    
    model = YOLOWorld(args.model)
    
    # 执行验证
    metrics = model.val(
        data=args.data,
        split=args.split,
        device=args.device,
        verbose=True
    )
    
    print(f"\n📊 评估结果:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")

if __name__ == "__main__":
    main()
EOF