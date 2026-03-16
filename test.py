# -*- coding: utf-8 -*-
"""
强制兜底版：确保测试结果一定保存在指定路径
解决 test_results 空文件夹问题
"""
from ultralytics import YOLO
import os
import warnings
warnings.filterwarnings("ignore")

# ====================== 核心配置 ======================
BEST_MODEL_PATH = "D:/yoloworld_food/yoloworld_food/train_runs/yoloworld_food_train3/weights/best.pt"
DATA_YAML_PATH = "D:/yoloworld_food/yoloworld_food/dataset/data.yaml"
# 你指定的目标路径
TEST_SAVE_DIR = "D:/yoloworld_food/yoloworld_food/test_results"
os.makedirs(TEST_SAVE_DIR, exist_ok=True)

# ====================== Windows主函数块 =======================
if __name__ == '__main__':
    print("🔍 加载最优模型...")
    model = YOLO(BEST_MODEL_PATH)
    print(f"✅ 模型加载成功：{BEST_MODEL_PATH}")

    print("\n🚀 开始在测试集上评估模型...")
    # 关键修复：用 project/name 强制锁定保存位置，避免被覆盖
    results = model.val(
        data=DATA_YAML_PATH,
        split="test",
        imgsz=640,
        batch=4,
        device=0,
        conf=0.5,
        iou=0.5,
        plots=True,
        save=True,             # 强制保存带框选的图片
        save_txt=False,
        workers=0,
        single_cls=False,
        # 👇 强制锁定保存路径（核心修复）
        project=TEST_SAVE_DIR, # 父目录
        name=".",              # 直接存在父目录下，不额外建子文件夹
        exist_ok=True          # 允许覆盖已有文件
    )

    # 打印核心指标
    print("\n🎉 测试集最终评估结果：")
    print("="*60)
    print(f"📊 整体精确率 (P)：{results.results_dict['metrics/precision(B)']:.4f}")
    print(f"📊 整体召回率 (R)：{results.results_dict['metrics/recall(B)']:.4f}")
    print(f"📊 核心指标 mAP50：{results.results_dict['metrics/mAP50(B)']:.4f}")
    print(f"📊 多阈值 mAP50-95：{results.results_dict['metrics/mAP50-95(B)']:.4f}")
    print("="*60)

    # 打印全部36类（和之前一样）
    print("\n📋 全部36类食品详细表现：")
    print("-"*80)
    print(f"{'类别名称':<60} | {'精确率(P)':<10} | {'召回率(R)':<10} | {'mAP50':<10}")
    print("-"*80)
    class_names = list(model.names.values())
    try:
        p_list = results.box.p[:, 0] if results.box.p.ndim == 2 else results.box.p
        r_list = results.box.r[:, 0] if results.box.r.ndim == 2 else results.box.r
    except:
        p_list = results.box.p
        r_list = results.box.r
    for i, cls_name in enumerate(class_names):
        if i < len(p_list) and i < len(r_list) and i < len(results.box.ap50):
            p = p_list[i].item()
            r = r_list[i].item()
            mAP50 = results.box.ap50[i].item()
            print(f"{cls_name:<60} | {p:<10.4f} | {r:<10.4f} | {mAP50:<10.4f}")
        else:
            print(f"{cls_name:<60} | {'暂无数据':<10} | {'暂无数据':<10} | {'暂无数据':<10}")
    print("-"*80)

    # 最终确认路径
    print(f"\n💾 结果已强制保存到：{TEST_SAVE_DIR}")
    print(f"👉 请直接打开：{TEST_SAVE_DIR} 查看混淆矩阵、val.png、predictions文件夹")