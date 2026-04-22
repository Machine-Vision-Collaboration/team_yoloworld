#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练结果可视化脚本
读取 results.csv 并绘制 Loss, mAP, Precision, Recall 曲线
用法: python scripts/visualize_results.py --run_dir runs/detect/snack_yoloworld_v1
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
sns.set(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Training Results")
    parser.add_argument("--run_dir", type=str, required=True, help="训练运行目录 (包含 results.csv)")
    parser.add_argument("--output", type=str, default=None, help="输出图片路径 (默认保存在 run_dir 下)")
    return parser.parse_args()

def plot_metrics(csv_path, output_prefix):
    if not os.path.exists(csv_path):
        print(f"❌ 错误: 找不到 results.csv: {csv_path}")
        return

    print(f"📈 正在读取数据: {csv_path}")
    df = pd.read_csv(csv_path)

    # 检查必要的列
    required_cols = ['epoch', 'box_loss', 'cls_loss', 'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)']
    # 处理可能的前缀差异 (不同版本 ultralytics 列名可能略有不同)
    # 简单化处理，假设标准列名，如果报错再调整
    # 常见的列名映射
    col_map = {
        'box_loss': 'box_loss',
        'cls_loss': 'cls_loss',
        'precision': None,
        'recall': None,
        'map50': None,
        'map': None
    }
    
    # 自动寻找列
    p_col = next((c for c in df.columns if 'precision' in c.lower()), None)
    r_col = next((c for c in df.columns if 'recall' in c.lower()), None)
    m50_col = next((c for c in df.columns if 'map50' in c.lower() and '95' not in c.lower()), None)
    m_col = next((c for c in df.columns if 'map50-95' in c.lower() or ( 'map' in c.lower() and '50' not in c.lower())), None)

    if not all([p_col, r_col, m50_col, m_col]):
        print("⚠️ 警告: 未找到所有标准指标列，尝试使用可用列绘图。")
        # 打印可用列供调试
        # print(df.columns)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Loss 曲线
    ax1 = axes[0, 0]
    if 'box_loss' in df.columns:
        ax1.plot(df['epoch'], df['box_loss'], label='Box Loss', color='blue')
    if 'cls_loss' in df.columns:
        ax1.plot(df['epoch'], df['cls_loss'], label='Cls Loss', color='orange')
    if 'dfl_loss' in df.columns:
        ax1.plot(df['epoch'], df['dfl_loss'], label='DFL Loss', color='green')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # 2. Precision & Recall
    ax2 = axes[0, 1]
    if p_col:
        ax2.plot(df['epoch'], df[p_col], label='Precision', color='purple')
    if r_col:
        ax2.plot(df['epoch'], df[r_col], label='Recall', color='cyan')
    ax2.set_title('Precision & Recall')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Score')
    ax2.legend()
    ax2.grid(True)

    # 3. mAP
    ax3 = axes[1, 0]
    if m50_col:
        ax3.plot(df['epoch'], df[m50_col], label='mAP50', color='red', linestyle='--')
    if m_col:
        ax3.plot(df['epoch'], df[m_col], label='mAP50-95', color='darkred', linewidth=2)
    ax3.set_title('Mean Average Precision (mAP)')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('mAP')
    ax3.legend()
    ax3.grid(True)

    # 4. 综合概览 (可选)
    ax4 = axes[1, 1]
    ax4.axis('off')
    summary_text = f"Training Summary\n"
    if len(df) > 0:
        last_row = df.iloc[-1]
        summary_text += f"Total Epochs: {int(last_row['epoch'])}\n"
        if p_col: summary_text += f"Final Precision: {last_row[p_col]:.4f}\n"
        if r_col: summary_text += f"Final Recall: {last_row[r_col]:.4f}\n"
        if m50_col: summary_text += f"Final mAP50: {last_row[m50_col]:.4f}\n"
        if m_col: summary_text += f"Final mAP50-95: {last_row[m_col]:.4f}\n"
    
    ax4.text(0.5, 0.5, summary_text, ha='center', va='center', fontsize=12, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))

    plt.tight_layout()
    
    save_path = output_prefix if output_prefix else os.path.join(os.path.dirname(csv_path), "training_curves.png")
    plt.savefig(save_path, dpi=300)
    print(f"✅ 图表已保存至: {save_path}")
    plt.show()

def main():
    args = parse_args()
    csv_path = os.path.join(args.run_dir, "results.csv")
    
    if not os.path.exists(args.run_dir):
        print(f"❌ 错误: 目录不存在: {args.run_dir}")
        return

    plot_metrics(csv_path, args.output)

if __name__ == "__main__":
    main()
